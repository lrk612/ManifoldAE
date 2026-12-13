"""Compare Phase 1, the saved MoE and graph-guided charts on native PDE fields.

python pde_transfer.py geo lo ks fhn_stable cylinder --source /path/to/repo
All outputs stay in out/pde_transfer/<tag>. Reuse a tag to score saved weights.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from learn import experts
from optimization import optimize
from pilot import OUT, ROOT, smooth, save_state
from prior import prior
from core.model import MoE_BottleneckNet
import data.pde as pde
from pde.run import SYSTEMS, SpatialMoEBottleneckNet, eigen_axes
from pde.evaluate import SAMPLES, generation_distance, reconstruct, sample


def encode(base, x):
    return base.encode(.99*x, x.new_full((len(x),1), .99))


def even(x, n):
    return x[torch.linspace(0,len(x)-1,min(len(x),n),device=x.device).long()]


@torch.no_grad()
def seams(net, track, scale):
    """Evaluate each switch on its own two observations and two selected experts."""
    labels, coords, losses, differences = [], [], [], []
    for x in track.split(64):
        h = encode(net.autoencoder,x)
        f,z = experts(net.moe,h)
        logits = net.moe.gate(h)
        y = net.autoencoder.decode(f.flatten(0,1)).unflatten(0,logits.shape)
        own = logits.argmax(1)
        labels.append(own)
        coords.append(z[torch.arange(len(x),device=x.device),own])
        losses.append((y-x[:,None]).square().mean(-1).sqrt()*scale)
        differences.append((y[:,:,None]-y[:,None]).square().mean(-1).sqrt()*scale)
    owner,z,err,gaps = map(torch.cat,(labels,coords,losses,differences))
    same = owner[1:]==owner[:-1]
    a = torch.where(~same)[0]
    result = dict(frames=len(track),active=len(owner.unique()),switches=len(a),
                  gap50=None,gap95=None,gap_max=None,both_ok=None,worst_error=None,
                  same_triples=None,reversals=None)
    if len(a):
        b = a+1
        u,v = owner[a],owner[b]
        values = torch.maximum(gaps[a,u,v],gaps[b,u,v])
        worst = torch.stack([err[a,u],err[a,v],err[b,u],err[b,v]]).amax(0)
        result.update(gap50=values.quantile(.5).item(),
                      gap95=values.quantile(.95).item(),gap_max=values.max().item(),
                      both_ok=int((worst<=.05).sum()),worst_error=worst.max().item())
    # A time-series reversal is only a proxy in 1D, not a rank test in 2D.
    if z.shape[1]==1:
        dz = z[1:,0]-z[:-1,0]
        valid = same[1:] & same[:-1]
        result.update(same_triples=int(valid.sum()),
                      reversals=int(((dz[1:]*dz[:-1]<0)&valid).sum()))
    return result


@torch.no_grad()
def evaluate(name, label, net, tracks, scale, ts, generate):
    seq = tracks.flatten(0,1)
    test = even(seq,1000)
    truth = even(seq if name=='fhn_stable' else test,SAMPLES)
    noise = torch.randn((SAMPLES,truth.shape[-1]),
                        generator=torch.Generator().manual_seed(20261129)).to(seq.device)
    row = dict(name=name,model=label,ts=ts)
    modes = [('global',None)] if label=='phase1' else [('soft',False),('hard',True)]
    for key,hard in modes:
        rec = reconstruct(net,test,hard)
        row[key+'_nrmse'] = (rec-test).square().mean().sqrt().item()*scale
        if generate:
            samples,_ = sample(net,noise,None if hard is None else ts,bool(hard))
            row[key+'_w1'] = generation_distance(truth,samples)*scale
    print('SCORES',row,flush=True)
    if label=='phase1':
        return [row]
    rows = []
    for i,track in enumerate(tracks):
        result = seams(net,track,scale)
        print('SEAMS',name,label,i,result,flush=True)
        rows.append(dict(row,trajectory=i,**result))
    return rows


def fit(net, x, ts, adj, cfg, teacher=None, refine=False):
    base,moe = net.autoencoder,net.moe
    k = moe.n_experts
    scale = x.square().sum(1).mean()
    nbr,target,mask,z,valid = adj
    nbr = torch.as_tensor(nbr,device=x.device)
    guide,wgt,labels,valid = [torch.as_tensor(a,device=x.device,dtype=x.dtype)
                              for a in (target,mask,z,valid)]
    with torch.no_grad():
        hidden = torch.cat([encode(base,v) for v in x.split(64)])
        hscale = (hidden-hidden.mean(0)).square().sum(1).mean()
        if refine:
            net.requires_grad_(True)
            guide = moe.gate(hidden)
            gap = guide.amax(1,keepdim=True)-guide
            # For any K, uncertainty is the gap between the first two logits.
            top = guide.topk(2,dim=1).indices
            margin = gap.gather(1,top[:,1:]).flatten()
            cut = margin.quantile(cfg.collar).clamp_min(2.5)
            areas = torch.where(margin<=cut)[0]
            wgt = (2.-gap/(.8*cut)).clamp(0,1)
            print('COLLAR',len(areas),float(cut),wgt.sum(0).tolist(),flush=True)
        goal = guide.softmax(1)
    if refine:
        rates,modules = [.0005,.00015],(moe,base)
    else:
        base.requires_grad_(False)
        base.decoder.requires_grad_(True)
        rates,modules = [.002,.00025],(moe,base.decoder)
    params = [{'params':module.parameters(),'lr':x.new_tensor(lr)}
              for module,lr in zip(modules,rates)]
    opt = torch.optim.Adam(params,fused=True,capturable=x.is_cuda)
    b = cfg.batch
    row = torch.arange(b,device=x.device)
    both = torch.arange(2*b,device=x.device)
    coeff = x.new_tensor([cfg.align,cfg.denoise,cfg.feature])

    def step():
        opt.zero_grad(set_to_none=True)
        if refine:
            near = areas[torch.randint(len(areas),(b//2,),device=x.device)]
            i = torch.cat((near,torch.randint(len(x),(b//2,),device=x.device)))
        else:
            i = torch.randint(len(x),(b,),device=x.device)
        j = nbr[i,torch.randint(nbr.shape[1],(b,),device=x.device)]
        ids = torch.cat((i,j))
        t = torch.rand((b,1),device=x.device)
        t = .01+.98*t if refine else ts+(.99-ts)*t
        source = x[j] if refine else x[i]
        if refine and cfg.uniform:
            source = x[torch.randint(len(x),(b,),device=x.device)]
        xt = t*source+(1-t)*torch.randn_like(source)
        h = encode(base,x[ids]) if refine else hidden[ids]
        hn = base.encode(xt,t)
        f,coords = experts(moe,torch.cat((h,hn)))
        scores = moe.gate(h)
        g,ng = scores.softmax(1),moe.gate(hn).softmax(1)
        route = -(scores.log_softmax(1)*goal[ids]).sum(1).mean()
        mix_h = (f[:2*b]*g[...,None]).sum(1)
        y,soft,den = base.decode(torch.cat((f.flatten(0,1),mix_h,hn))).split([3*b*k,2*b,b])
        y = y.unflatten(0,(3*b,k))
        w = wgt[ids]
        err = y[:2*b]-x[ids,None]
        clean = (err.square().sum(-1)*w).sum(1).mean()/scale
        delta = (x[i]-x[j]).square().sum(-1).clamp_min(.00001*scale)
        secant = ((err[:b]-err[b:]).square().sum(-1)/delta[:,None]*torch.minimum(w[:b],w[b:])).sum(1).mean()
        mix = (soft-x[ids]).square().sum(-1).mean()/scale
        if refine:
            first,other = top[i].unbind(1)
            second = torch.where(margin[i]<=cut,other,first)
            swap = torch.rand((b,),device=x.device)>.5
            u,v = torch.where(swap,second,first),torch.where(swap,first,second)
            origin = coords[row,u]
            shift = origin+.008*F.normalize(torch.randn_like(origin),dim=1)
            shifted = torch.stack([e.decoder(shift) for e in moe.experts],1)[row,u]
            initial = torch.cat((y[row,u],base.decode(shifted)))
            f2,_ = experts(moe,encode(base,initial))
            mapped = base.decode(f2[both,v.repeat(2)])
            _,z2 = experts(moe,encode(base,mapped))
            dr = z2[both,u.repeat(2)]-torch.cat((origin,shift))
            cycle = ((dr[:b]-dr[b:])/.008).square().sum(-1).mean()
            match = (mapped-initial).square().sum(-1).mean()/scale+.1*dr.square().sum(-1).mean()
            mse = ((y[2*b:]-source[:,None]).square().sum(-1)*ng).sum(1)
            val = torch.where(t[:,0]>=ts,mse,(den-source).square().sum(-1))
            noisy = (val/(1.-t[:,0]).square()).mean()/scale
            loss = (clean+.5*mix+cfg.refine_secant*secant+.004*route+cfg.cycle*cycle+
                    cfg.match*match+cfg.noise*noisy)
            parts = (clean,mix,secant,cycle,match,noisy)
        else:
            align = ((coords[:2*b]-labels[ids]).square().sum(-1)*w*valid[ids]).sum(1).mean()
            feat = ((f[:2*b]-h[:,None]).square().sum(-1)*w).sum(1).mean()/hscale
            ref = teacher(xt,t)
            noisy = ((y[2*b:]-ref[:,None]).square().sum(-1)*ng).sum(1).mean()/scale
            shared = (den-ref).square().sum(-1).mean()/scale
            loss = (clean+.5*mix+cfg.route*route+coeff[0]*align+coeff[1]*noisy+
                    cfg.secant*secant+coeff[2]*feat+.25*shared)
            parts = (clean,mix,route,align,noisy,secant,feat,shared)
        loss.backward()
        opt.step()
        return torch.stack(parts).detach()

    def anneal(s):
        cool = max(0.,1-2*s)**2
        coeff[0].fill_(cfg.align*cool)
        coeff[1].fill_(cfg.denoise*(.1+.9*cool))
        coeff[2].fill_(cfg.feature*(.02+.98*cool))

    if refine:
        optimize(step,opt,rates,cfg.refine_steps,'refined',floor=.01,every=500)
    else:
        optimize(step,opt,rates,cfg.steps,'geo',anneal=anneal,every=500)


def run(name,cfg):
    pde.RAW = cfg.source/'data/raw'
    data = pde.load_data(name)
    raw = data.pop('diffusion_train').to(cfg.device)
    d = SYSTEMS[name][0]
    k = cfg.factor*d
    root = cfg.source/'log'/name/f'x{raw.shape[1]}_z64/seed1'
    folder = OUT/'pde_transfer'/cfg.tag
    folder.mkdir(exist_ok=True,parents=True)

    def load(path):
        return torch.load(path,map_location='cpu',weights_only=True)

    stats = load(root/'normalization.pth')
    center,scale = (stats[key].to(cfg.device) for key in ('center','scale'))
    if not (torch.allclose(center,raw.mean(0),atol=1e-6) and
            torch.allclose(scale,(raw-center).square().mean().sqrt(),atol=1e-6)):
        raise ValueError('Training data differ from the source checkpoint.')
    x = (raw-center)/scale
    del raw
    tracks = (data['test'].to(cfg.device)-center)/scale
    ref = data['evaluation_scale']
    if name in ('lo','ks'):
        train = even(data['train'].flatten(0,1),2048).to(cfg.device)
        ref = (train-train.mean(0)).square().mean().sqrt()
    factor = scale.item()/ref.item()
    torch.manual_seed(1)
    ts,_ = eigen_axes(x)
    print('PDE',name,'K',k,'d',d,'ts',ts,'scale',factor,flush=True)
    rows = []

    def model(count=k):
        if name=='ks':
            net = MoE_BottleneckNet(x.shape[1],64,intrinsic_dim=d,n_experts=count)
        else:
            net = SpatialMoEBottleneckNet(data['field_shape'],64,d,count)
        return net.to(cfg.device).eval()

    def score(label,net):
        rows.extend(evaluate(name,label,net,tracks,factor,ts,not cfg.skip_generation))

    baseline = model(2*d)
    baseline.load_state_dict(load(root/f'K{2*d}D{d}/MoE/model.pth'))
    phase1 = load(root/'model.pth')
    if any(not torch.equal(v.cpu(),phase1[key]) for key,v in baseline.autoencoder.state_dict().items()):
        raise ValueError('Baseline and Phase 1 have different backbones.')
    teacher = baseline.autoencoder.requires_grad_(False)
    score('phase1',teacher)
    score('v7',baseline)
    torch.manual_seed(cfg.seed)
    u,s,_ = torch.pca_lowrank(x,q=32,center=True,niter=4)
    print('PCA',name,'retained',float(s.square().sum()/x.square().sum()),flush=True)
    adj = prior((u*s).cpu().numpy(),d,k,cfg.nn,cfg.seed,spread=cfg.spread)
    torch.manual_seed(cfg.seed)
    net = model()
    net.autoencoder.load_state_dict(phase1)
    smooth(net.autoencoder,cfg.beta)
    smooth(net.moe,cfg.local_beta)
    settings = {key:val for key,val in vars(cfg).items()
                if key not in ('names','skip_generation','source','device','tag')}
    for label in ['geo']+(['refined'] if cfg.refine_steps else []):
        path = folder/f'{name}_{label}.pth'
        if path.is_file():
            ck = load(path)
            keys = settings if label=='refined' else set(settings)-{
                'refine_steps','collar','refine_secant','match','cycle','noise'}
            saved = dict({'uniform':False,'factor':2},**ck['args'])
            if any(saved[key]!=settings[key] for key in keys):
                raise ValueError(f'{path} has different training settings. Choose a new tag.')
            net.load_state_dict(ck['model'])
        else:
            fit(net,x,ts,adj,cfg,teacher=teacher,refine=label=='refined')
            save_state(path,{'model':net.state_dict(),'args':settings,'name':name,'ts':ts})
        score(label,net)

    filename = f'{name}_scores.csv' if not cfg.skip_generation else f'{name}_reconstruction.csv'
    with (folder/filename).open('w',newline='') as handle:
        columns = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('names',nargs='+',choices=SYSTEMS)
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    p.add_argument('--skip-generation',action='store_true')
    p.add_argument('--factor',type=int,default=2)
    p.add_argument('--uniform',action='store_true')
    p.add_argument('--steps',type=int,default=6000)
    p.add_argument('--batch',type=int,default=24)
    p.add_argument('--nn',type=int,default=40)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--beta',type=float,default=18.)
    p.add_argument('--local-beta',type=float,default=6.)
    p.add_argument('--align',type=float,default=0.)
    p.add_argument('--feature',type=float,default=.1)
    p.add_argument('--denoise',type=float,default=.2)
    p.add_argument('--secant',type=float,default=.01)
    p.add_argument('--route',type=float,default=.02)
    p.add_argument('--spread',type=float,default=1.)
    p.add_argument('--refine-steps',type=int,default=0)
    p.add_argument('--refine-secant',type=float,default=.02)
    p.add_argument('--collar',type=float,default=.3)
    p.add_argument('--cycle',type=float,default=.001)
    p.add_argument('--match',type=float,default=.5)
    p.add_argument('--noise',type=float,default=.00002)
    args = p.parse_args()
    if args.batch<2 or args.batch%2 or not 0<=args.collar<=1:
        p.error('Use a positive even batch size and collar in [0,1].')
    print(args,flush=True)
    torch.set_num_threads(2)
    for system in args.names:
        run(system,args)
