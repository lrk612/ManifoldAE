"""Fit inverse transitions by matching nearby displacements in learned coordinates."""
import argparse
import time
import torch
from torch.nn import functional as F
import numpy as np

from pilot import OUT, ROOT, SYSTEMS, prepare, load, neighbors, save_state
from core.model import BottleneckNet
from learn import experts
from optimization import optimize


def refine(name,cfg,*,data_seed=1,log_root=ROOT/'log'):
    dest = OUT/cfg.tag/f'{name}.pth'
    if dest.exists():
        return
    dest.parent.mkdir(exist_ok=True,parents=True)
    start = time.time()
    _,data,_,ts,_ = prepare(name,data_seed)
    state = torch.load(OUT/cfg.source/f'{name}.pth',map_location='cpu',weights_only=True)
    if state.get('data_seed',1)!=data_seed:
        raise ValueError('Chart and data seeds differ')
    net = load(name,cfg.source,cfg.device)
    if cfg.teacher:
        teacher = BottleneckNet(64).to(cfg.device).requires_grad_(False)
        teacher.load_state_dict(torch.load(log_root/name/'x64_z64'/f'seed{data_seed}'/'model.pth',
                                             map_location='cpu',weights_only=True))
    x = data.to(cfg.device)
    base = net.autoencoder
    moe = net.moe
    torch.manual_seed(cfg.seed)
    scale = (x-x.mean(0)).square().sum(1).mean()
    nbr = neighbors(x,40)
    enc = lambda a: base.encode(.99*a,a.new_full((len(a),1),.99))
    with torch.no_grad():
        logits = moe.gate(enc(x))
        gap = logits.amax(1,keepdim=True)-logits
        mask = (2.-gap/2).clamp(0,1)
        goal = logits.softmax(1)
        pairs = torch.nonzero(gap<2.5)
        areas = torch.where((gap<2.5).sum(1)>1)[0]
        if len(areas)==0:
            raise ValueError('No observed overlap')
        print(name,len(areas),len(pairs),flush=True)
    size = cfg.batch
    # A separate stream keeps chart samples, times, perturbations and initialization
    # paired across the two denoising samplers, including during CUDA replay.
    if cfg.uniform:
        rng = torch.Generator(device=x.device).manual_seed(cfg.seed+817)
        draws = torch.randint(len(x),(cfg.steps,size),device=x.device,generator=rng)
        cursor = torch.zeros(1,dtype=torch.long,device=x.device)
    lr = [.0005,.00015]
    options = [{'params':params,'lr':x.new_tensor(rate)} for params,rate in
               zip((moe.parameters(),base.parameters()),lr)]
    opt = torch.optim.Adam(options,fused=True,capturable=x.is_cuda)
    row = torch.arange(size,device=cfg.device)
    def get_layer(key,idx):
        group = [getattr(e,key) for e in moe.experts]
        block = []
        for layer in [0,2]:
            w = torch.stack([el[layer].weight for el in group])[idx]
            b = torch.stack([el[layer].bias for el in group])[idx]
            block.append((w,b))
        def forward(value):
            for step,(w,b) in enumerate(block):
                value = torch.baddbmm(b[:,None],value,w.transpose(1,2))
                if step==0:
                    value = group[0][1](value)
            return value
        return forward

    def step():
        opt.zero_grad(set_to_none=True)
        # Equalize interior and two-chart stencils without using evaluation labels.
        near = areas[torch.randint(len(areas),(size//2,),device=x.device)]
        i = torch.cat((near,torch.randint(len(x),(size//2,),device=x.device)))
        j = nbr[i,torch.randint(nbr.shape[1],(size,),device=x.device)]
        ids = torch.cat([i,j])
        t = (.01+.98*torch.rand((size,1),device=x.device))
        source = j
        if cfg.uniform:
            source = draws.index_select(0,cursor)[0]
            cursor.add_(1).remainder_(cfg.steps)
        xt = t*x[source]+(1-t)*torch.randn_like(x[source])
        h = torch.cat([enc(x[ids]),base.encode(xt,t)])
        f,z = experts(moe,h)
        score = moe.gate(h)
        probs = score.softmax(1)
        g,ng = probs.split((2*size,size))
        w = mask[ids]
        y = base.decode(f.flatten(0,1)).unflatten(0,probs.shape)
        err = y[:2*size]-x[ids,None]
        clean = (err.square().sum(-1)*w).sum(1).mean()/scale
        a,b = err.chunk(2)
        delta = (x[i]-x[j]).square().sum(-1).clamp_min(.00001*scale)
        secant = (((a-b).square().sum(-1)/delta[:,None])*torch.minimum(*w.chunk(2))).sum(1).mean()
        mix = (base.decode((f[:2*size]*g[...,None]).sum(1))-x[ids]).square().sum(-1).mean()/scale
        route = -(score[:2*size].log_softmax(1)*goal[ids]).sum(1).mean()
        # Check both directions, including self-inversion on single-chart interiors.
        first = logits[i].argmax(1)
        sample = torch.rand_like(logits[i]).masked_fill(gap[i]>=2.5,-1.)
        sample.scatter_(1,first[:,None],-.5)
        second = sample.argmax(1)
        reverse = torch.rand_like(first,dtype=x.dtype)>.5
        u,v = torch.where(reverse,second,first),torch.where(reverse,first,second)
        origin = z[row,u]
        dz = .008*F.normalize(torch.randn_like(origin),dim=-1)
        zi = torch.stack((origin,origin+dz),1)
        def phi(branch,a):
            return get_layer('encoder',branch)(enc(a.flatten(0,1)).view(size,2,-1))
        def psi(branch,a):
            return base.decode(get_layer('decoder',branch)(a).flatten(0,1)).view(size,2,-1)
        initial = psi(u,zi)
        mapped = psi(v,phi(v,initial))
        back = phi(u,mapped)
        dr = back-zi
        change = dr[:,1]-dr[:,0]
        cycle = (change/.008).square().sum(-1).mean()
        match = (mapped-initial).square().sum(-1).mean()/scale
        position = dr.square().sum(-1).mean()
        # Retain denoising for the early global and late routed parts of sampling.
        shared = base.decode(h[2*size:])
        target = teacher(xt,t) if cfg.teacher else x[source]
        mse = ((y[2*size:]-target[:,None]).square().sum(-1)*ng).sum(1)
        global_err = (shared-target).square().sum(-1)
        val = torch.where(t[:,0]>=ts,mse,global_err)
        noisy = (val/(1.-t[:,0]).square()).mean()/scale
        loss = (clean+.5*mix+cfg.secant*secant+.004*route+cfg.cycle*cycle+
                cfg.match*(match+.1*position)+cfg.noise*noisy)
        loss.backward()
        opt.step()
        return torch.stack([clean,mix,secant,cycle,match,position,noisy]).detach()

    optimize(step,opt,lr,cfg.steps,name,floor=.01)
    save_state(dest,{'model':net.state_dict(),'args':state['args'],'refine':vars(cfg),
                     'data_seed':data_seed})
    print('DONE',name,round(time.time()-start,1),flush=True)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('source')
    parser.add_argument('names',nargs='+',choices=SYSTEMS)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--seed',type=int,default=1)
    parser.add_argument('--steps',type=int,default=6000)
    parser.add_argument('--batch',type=int,default=128)
    parser.add_argument('--cycle',type=float,default=.001)
    parser.add_argument('--secant',type=float,default=.02)
    parser.add_argument('--noise',type=float,default=.00002)
    parser.add_argument('--match',type=float,default=.5)
    parser.add_argument('--teacher',action='store_true')
    parser.add_argument('--uniform',action='store_true',help='Separate denoising samples from the oversampled seams.')
    return parser.parse_args(argv)


if __name__ == '__main__':
    cfg = arguments()
    print(cfg,flush=True)
    for name in cfg.names:
        refine(name,cfg)
