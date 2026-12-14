"""Fit overlapping experts to connected targets inferred from unordered observations."""
import argparse
import copy
from heapq import heappop, heappush
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
import torch
from torch.nn import functional as F

from pilot import OUT, ROOT, prepare, load, save_state
from prior import graph, centers
from cycle_gate import CleanGate
from verify import encode
from learn import experts
from optimization import optimize
from coverage_probe import fields, checkpoint, pde
from joint_eval import evaluate
from flow_test import heldout
from report import table


def grow(adj,scores):
    """Keep the largest piece per label and attach new points along graph edges."""
    owner = scores.argmax(1)
    label = np.full(len(owner),-1,dtype=int)
    for k in range(scores.shape[1]):
        ids = np.flatnonzero(owner==k)
        if not len(ids):
            raise ValueError('Empty expert in the starting partition.')
        _,part = connected_components(adj[ids][:,ids],directed=False)
        label[ids[part==np.bincount(part).argmax()]] = k
    gap = scores.max(1,keepdims=True)-scores
    queue = []

    def extend(i,barrier,length):
        for edge in range(adj.indptr[i],adj.indptr[i+1]):
            j = adj.indices[edge]
            if label[j]<0:
                heappush(queue,(max(barrier,gap[j,label[i]]),length+adj.data[edge],j,label[i]))

    for i in np.flatnonzero(label>=0):
        extend(i,0.,0.)
    while queue:
        barrier,length,i,k = heappop(queue)
        if label[i]<0:
            label[i] = k
            extend(i,barrier,length)
    if (label<0).any():
        raise ValueError('A graph component contains no retained seed.')
    return label


def targets(x,adj,scores,mode,seed):
    if mode=='free':
        return scores.argmax(1)
    if mode=='grow':
        return grow(adj,scores)
    if mode=='distance':
        # Match one graph cell to each trained expert by maximum agreement.
        k = scores.shape[1]
        cells = centers(x,adj,k,seed,False)[0].argmin(1)
        match = np.zeros((k,k),int)
        np.add.at(match,(cells,scores.argmax(1)),1)
        _,perm = linear_sum_assignment(-match)
        return perm[cells]
    raise ValueError(mode)


def fit(net,x,ts,scale,adj,labels,cfg,extra=None):
    """A point learns its own label. Its expert reconstructs both ends of a sampled edge."""
    torch.manual_seed(cfg.seed)
    net.requires_grad_(False)
    base,moe = net.autoencoder,net.moe
    h = encode(net,x)
    teacher = copy.deepcopy(moe)
    degree = np.diff(adj.indptr)
    if not degree.min():
        raise ValueError('Isolated training vertex.')
    ptr = torch.as_tensor(adj.indptr,device=x.device,dtype=torch.long)
    dst = torch.as_tensor(adj.indices,device=x.device,dtype=torch.long)
    label = torch.as_tensor(labels,device=x.device,dtype=torch.long)
    # Use the same uniform anchors and edges across all three target constructions.
    b = cfg.batch
    row = torch.arange(b,device=x.device)
    rates = [.001,.0005]
    groups = [dict(params=m.requires_grad_(True).parameters(),lr=x.new_tensor(lr))
              for m,lr in zip((moe.gate,moe.experts),rates)]
    opt = torch.optim.Adam(groups,fused=True,capturable=x.is_cuda)

    def step():
        opt.zero_grad(set_to_none=True)
        i = torch.randint(len(x),(b,),device=x.device)
        j = dst[ptr[i]+(torch.rand((b,),device=x.device)*(ptr[i+1]-ptr[i])).long()]
        k = label[i]
        t = ts+(.99-ts)*torch.rand((b,1),device=x.device)
        noisy = base.encode(t*x[i]+(1.-t)*torch.randn_like(x[i]),t)
        scores,noisy_scores = moe.gate(torch.cat([h[i],noisy])).chunk(2)
        route = F.cross_entropy(scores,k)
        old = teacher.gate(noisy).softmax(1)
        stable = F.kl_div(noisy_scores.log_softmax(1),old,reduction='batchmean')
        other = (old.cumsum(1)<torch.rand_like(t)).sum(1).clamp_max(old.shape[1]-1)
        ref = base.decode(experts(teacher,noisy)[0][row,other])
        a,z,v = experts(moe,torch.cat([h[i],h[j],noisy]))[0].chunk(3)
        y = base.decode(a.flatten(0,1)).unflatten(0,a.shape[:2])
        mix = (scores.softmax(1)[...,None]*y).sum(1)
        w,pred = base.decode(torch.cat([z[row,k],v[row,other]])).chunk(2)
        r,s = y[row,k]-x[i],w-x[j]
        rec = .5*(r.square().mean()+s.square().mean())*scale**2
        soft = (mix-x[i]).square().mean()*scale**2
        dist = (x[i]-x[j]).square().mean(1).clamp_min(1.e-10/scale**2)
        secant = ((r-s).square().mean(1)/dist).mean()
        distill = (pred-ref).square().mean()*scale**2
        loss = rec+.5*soft+.1*distill+.05**2*(route+.25*stable+secant)
        if extra is not None:
            loss = loss+extra(net,scores,k)
        loss.backward()
        opt.step()
        return torch.stack([rec,soft,route,stable,secant,distill]).detach()

    optimize(step,opt,rates,cfg.steps,'connected',every=1000,floor=.01)


def inputs(cfg):
    name = cfg.name
    if name=='ks':
        tracks,scale,models = fields(name,cfg,('matched',))
        net = models['matched'].to(cfg.device).eval()
        raw = pde.load_data(name)['diffusion_train']
        stats = checkpoint(cfg.source/'log'/name/f'x{raw.shape[1]}_z64/seed1/normalization.pth')
        x = ((raw-stats['center'])/stats['scale']).to(cfg.device)
        state = checkpoint(OUT/cfg.start/'ks.pth')
        net.load_state_dict(state['model'])
        return net,state,x,scale,state['ts'],tracks
    net = load(name,cfg.start,cfg.device)
    state = checkpoint(OUT/cfg.start/f'{name}.pth')
    if state.get('data_seed',1)!=1 or 'adapter' in state:
        raise ValueError('Use the uncalibrated seed 1 model.')
    ds,x,_,ts,_ = prepare(name,1)
    scale = 1./(x-x.mean(0)).square().mean().sqrt().item()
    return net,state,x.to(cfg.device),scale,ts,ds


def scoring(models,x):
    """Use one fixed training feature radius because the shared encoder is frozen."""
    h = encode(next(iter(models.values())),x)
    radius = (h-h.mean(0)).square().sum(-1).mean().sqrt()
    variants = {}
    for tag,model in models.items():
        variants[tag] = model
        alt = copy.deepcopy(model)
        alt.moe.gate = CleanGate(alt,radius,'bounded')
        variants[tag+'_bounded'] = alt
    return variants


def run(cfg):
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    net,state,x,scale,ts,ds = inputs(cfg)
    data = x.cpu().numpy()
    adj,_ = graph(data,cfg.degree)
    with torch.no_grad():
        prior = scoring({'base':net},x)['base_bounded']
        scores = prior.moe.gate(encode(net,x)).cpu().numpy()
    models = {'base':net}
    for mode in cfg.modes:
        labels = targets(data,adj,scores,mode,cfg.seed)
        print('TARGET',mode,np.bincount(labels),flush=True)
        fitted = copy.deepcopy(net)
        fit(fitted,x,ts,scale,adj,labels,cfg)
        models[mode] = fitted
        settings = dict(start=cfg.start,seed=cfg.seed,steps=cfg.steps,batch=cfg.batch,
                        degree=cfg.degree,mode=mode)
        dest = folder/mode
        dest.mkdir()
        save_state(dest/f'{cfg.name}.pth',dict(state,model=fitted.state_dict(),connected=settings))
    with torch.no_grad():
        variants = scoring(models,x)
        tracks = heldout(ds).to(cfg.device) if cfg.name=='lorenz' else ds
        rows = evaluate(cfg.name,variants,tracks,scale,x,2)
    table(folder/'scores.csv',[dict(start=cfg.start,**r) for r in rows])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('ks','lorenz'))
    p.add_argument('tag')
    p.add_argument('start')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--modes',nargs='+',choices=('free','grow','distance'),default=['free','grow','distance'])
    p.add_argument('--device',default='cuda')
    p.add_argument('--degree',type=int,default=8)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--batch',type=int,default=120)
    torch.set_num_threads(1)
    run(p.parse_args())
