"""Learn overlapping local charts from a Phase 1 denoiser and unlabeled observations."""
import argparse
import copy
import time
import numpy as np
import torch
from torch.nn import functional as F
from pilot import OUT, ROOT, SYSTEMS, MoE_BottleneckNet, smooth, save_state, prepare
from prior import prior
from optimization import optimize


def experts(moe,h):
    # Vectorize the independent MLPs without changing their parameters.
    def block(key, x):
        layers = [getattr(m,key) for m in moe.experts]
        for i in (0,2):
            w = torch.stack([layer[i].weight for layer in layers])
            b = torch.stack([layer[i].bias for layer in layers])
            x = torch.baddbmm(b[:,None,:],x,w.transpose(1,2))
            if i==0:
                x = layers[0][1](x)
        return x
    z = block('encoder',h[None].expand(moe.n_experts,-1,-1))
    return block('decoder',z).transpose(0,1), z.transpose(0,1)


class NoCover(ValueError):
    """Every proposed training cover failed a geometric check."""


def train(name,cfg,*,data_seed=1,log_root=ROOT/'log',anchors=None,initial=None,observations=None):
    dest = OUT/cfg.tag/f'{name}.pth'
    if dest.exists():
        return
    dest.parent.mkdir(exist_ok=True,parents=True)
    start = time.time()
    if observations is None:
        _,data,_,ts,_ = prepare(name,data_seed)
        d = SYSTEMS[name][0]
    else:
        data,ts,d = observations
        if data.ndim!=2 or data.shape[1]!=64 or d<1:
            raise ValueError('Expected observations in 64 dimensions and positive intrinsic dimension')
    torch.manual_seed(cfg.seed)
    k = cfg.factor*d
    if anchors is not None:
        if cfg.auto:
            raise ValueError('Supply graph centers or select them automatically.')
        k = len(anchors)
        cfg.anchors = list(map(int,anchors))
    if cfg.auto:
        from cover import choose
        if cfg.euclidean:
            raise ValueError('Automatic selection requires graph distances.')
        if cfg.edge_aware:
            if cfg.spread!=1.:
                raise ValueError('Boundary screening expects unit spread')
            from edge_cover import screen
            trials = list(screen(data.numpy(),d,[cfg.seed],cfg.nn,cfg.limit))
            k = trials[-1]['K'] if trials[-1]['accepted'] else None
        else:
            k, trials = choose(data.numpy(), d, cfg.seed, cfg.nn, cfg.spread, cfg.limit)
        print('COVER', name, trials, flush=True)
        if k is None:
            raise NoCover(f'{name}: no candidate passed the distance check')
    nbr,target,mask,z,valid = prior(data.numpy(),d,k,cfg.nn,cfg.seed,cfg.euclidean,cfg.spread,anchors)
    nbr = torch.as_tensor(nbr,device=cfg.device)
    guide,mask,z,valid = [torch.as_tensor(a,device=cfg.device,dtype=torch.float32)
                          for a in (target,mask,z,valid)]
    x = data.to(cfg.device).contiguous()
    scale = (x-x.mean(0)).square().sum(1).mean()
    net = MoE_BottleneckNet(64,intrinsic_dim=d,n_experts=k).to(cfg.device)
    base = net.autoencoder
    if initial is None:
        initial = torch.load(log_root/name/'x64_z64'/f'seed{data_seed}'/'model.pth',
                             map_location='cpu',weights_only=True)
    base.load_state_dict(initial)
    # A clean probe must remove BOTH noisy losses, including decoder distillation.
    endpoint = getattr(cfg,'endpoint_only',False)
    teacher = None if endpoint else copy.deepcopy(base).requires_grad_(False)
    smooth(base,cfg.beta).requires_grad_(False)
    smooth(net.moe,cfg.local_beta)
    base.decoder.requires_grad_(True)
    with torch.no_grad():
        h = base.encode(.99*x,x.new_full((len(x),1),.99))
        hscale = (h-h.mean(0)).square().sum(1).mean()
        goal = guide.softmax(1)
    lr = [.002,.00025]
    options = [{'params':params,'lr':x.new_tensor(rate)} for params,rate in
               zip((net.moe.parameters(),base.decoder.parameters()),lr)]
    opt = torch.optim.Adam(options,fused=x.is_cuda,capturable=x.is_cuda)
    size = cfg.batch
    pair_nn = getattr(cfg,'pair_nn',None)
    if pair_nn is None:
        pair_nn = cfg.nn
    if not 1<=pair_nn<=cfg.nn:
        raise ValueError('Pair neighborhoods must fit inside the graph neighborhood.')
    coeff = x.new_tensor([cfg.align,cfg.denoise,cfg.secant,cfg.feature])

    def step():
        opt.zero_grad(set_to_none=True)
        i = torch.randint(len(x),(size,),device=x.device)
        j = nbr[i,torch.randint(pair_nn,(size,),device=x.device)]
        ids = torch.cat((i,j))
        hidden = h[ids]
        if not endpoint:
            t = ts+(.99-ts)*torch.rand((size,1),device=x.device)
            xt = t*x[i]+(1-t)*torch.randn_like(x[i])
            hidden = torch.cat((hidden,base.encode(xt,t)))
        f,coords = experts(net.moe,hidden)
        score = net.moe.gate(hidden)
        probs = score.softmax(1)
        g,ng = probs[:2*size],probs[2*size:]
        w = mask[ids]
        # Locality guides the gate. Actual assignments are inferred by the query-key network.
        route = -(score[:2*size].log_softmax(1)*goal[ids]).sum(1).mean()
        align = ((coords[:2*size]-z[ids]).square().sum(-1)*w*valid[ids]).sum(1).mean()
        feature = ((f[:2*size]-h[ids,None]).square().sum(-1)*w).sum(1).mean()/hscale
        y = base.decode(f.flatten(0,1)).unflatten(0,probs.shape)
        err = y[:2*size]-x[ids,None]
        clean = (err.square().sum(-1)*w).sum(1).mean()/scale
        a,b = err.chunk(2)
        delta = (x[i]-x[j]).square().sum(-1).clamp_min(.00001*scale)
        secant = (((a-b).square().sum(-1)/delta[:,None])*torch.minimum(*w.chunk(2))).sum(1).mean()
        soft = (y[:2*size]*g[...,None]).sum(1)
        mix = (soft-x[ids]).square().sum(-1).mean()/scale
        # Keep noisy predictions close to the Phase 1 conditional mean.
        noisy = shared = clean.new_zeros(())
        if not endpoint:
            teacher_y = teacher(xt,t)
            noisy = ((y[2*size:]-teacher_y[:,None]).square().sum(-1)*ng).sum(1).mean()/scale
            shared = (base.decode(hidden[2*size:])-teacher_y).square().sum(-1).mean()/scale
        loss = (clean+.5*mix+cfg.route*route+coeff[0]*align+coeff[1]*noisy+
                coeff[2]*secant+coeff[3]*feature+.25*shared)
        loss.backward()
        opt.step()
        return torch.stack([clean,mix,route,align,noisy,secant,feature,shared]).detach()

    def anneal(s):
        cool = max(0.,1-2*s)**2
        coeff[0].fill_(cfg.align*cool)
        coeff[1].fill_(cfg.denoise*(.1+.9*cool))
        coeff[3].fill_(cfg.feature*(.02+.98*cool))

    optimize(step,opt,lr,cfg.steps,name,anneal)
    save_state(dest,{'model':net.state_dict(),'args':vars(cfg),'data_seed':data_seed})
    print('DONE',name,round(time.time()-start,1),flush=True)


def arguments(argv=None,*,systems=SYSTEMS):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('names',nargs='+',choices=systems)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--factor',type=int,default=2)
    parser.add_argument('--auto', action='store_true', help='Select K by training graph stress')
    parser.add_argument('--edge-aware',action='store_true',help='With --auto, reject split boundary traces')
    parser.add_argument('--limit',type=float,default=.1)
    parser.add_argument('--seed',type=int,default=1)
    parser.add_argument('--steps',type=int,default=6000)
    parser.add_argument('--batch',type=int,default=160)
    parser.add_argument('--nn',type=int,default=40)
    parser.add_argument('--beta',type=float,default=18.)
    parser.add_argument('--local-beta',type=float,default=6.)
    parser.add_argument('--align',type=float,default=.05)
    parser.add_argument('--feature',type=float,default=.1)
    parser.add_argument('--denoise',type=float,default=.2)
    parser.add_argument('--endpoint-only',action='store_true',
                        help='Use only clean features in the shared and expert objectives')
    parser.add_argument('--secant',type=float,default=.01)
    parser.add_argument('--route',type=float,default=.02)
    parser.add_argument('--spread',type=float,default=1.)
    parser.add_argument('--euclidean',action='store_true')
    args = parser.parse_args(argv)
    if args.edge_aware and not args.auto:
        parser.error('--edge-aware requires --auto')
    return args


if __name__=='__main__':
    cfg = arguments()
    print(cfg,flush=True)
    for name in cfg.names:
        train(name,cfg)
