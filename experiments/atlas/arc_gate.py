"""Learn bounded penalties for conflicting edges using only the training archive."""
import argparse
import copy
import math

import torch
from torch import nn

from arc_access import alternatives,conflicts,load_cache
from arc_search import options,positions,tracks
from connected_fit import inputs
from pilot import OUT
from report import table
from scale_fit import build,identity
from verify import encode


def features(x,centers,width):
    # Squared distances via centered GEMM. No dependence on other batch members.
    u,v = x-centers[:1],centers-centers[:1]
    r = u.square().sum(1,keepdim=True)+v.square().sum(1)-2*(u@v.T)
    return torch.exp(-.5*r.clamp_min(0.)/width.square())


class Penalty(nn.Module):
    """Nonpositive logit increments. No trajectory, label or true x_0 at inference."""
    def __init__(self,gate,centers,width,weights,budget):
        super().__init__()
        self.original = gate
        self.budget = budget
        for name,v in [('centers',centers),('width',width),('weights',weights)]:
            self.register_buffer(name,v)

    def forward(self,h):
        s = self.original(h)
        if not len(self.centers):
            return s
        d = self.centers.shape[1]
        u,t = h[:,-1-d:-1],h[:,-1:]
        intensity = features(u,self.centers,self.width)@self.weights
        # Uncertainty in each component of the available x_t / t.
        noise = ((1.-t)/t).square()
        var = self.width.square().median()/d
        reliability = ((var+(.01/.99)**2)/(noise+var)).clamp_max(1.)
        return s+self.budget*reliability*torch.expm1(-intensity)


def targets(group,budget):
    k,p,s,e,ids,t = group
    # Lower just one score. The remaining winner must be the same expert at
    # all six sites and reconstruct them all. Pick the cheaper side per root.
    old = s.gather(3,k[:,None,None,None].expand(-1,2,s.shape[2],1)).squeeze(3)
    alt = s.scatter(3,k[:,None,None,None].expand(-1,2,s.shape[2],1),-torch.inf)
    score,j = alt.max(3)
    fit = (e.gather(3,j[...,None]).squeeze(3)<=.05).all(2)
    fit &= (j==j[:,:,:1]).all(2)
    cost = (.5+old-score).amax(2).masked_fill(~fit,torch.inf)
    amount,side = cost.min(1)
    r = torch.where(amount<budget-.02)[0]
    return r,side[r],j[r,side[r],0]


def risk(base,packed,cache):
    """Include currently inactive collisions in the buffer for a no-new-root penalty."""
    sites = []
    for k,(pair,t) in enumerate(cache):
        if len(pair):
            p = positions(packed[2],pair,t)
            sites.append((p,pair.new_full((len(pair),),k)))
    u,k = map(torch.cat,zip(*sites))
    s = base.moe.gate(encode(base,u)).unflatten(0,(-1,2))
    return u,s,k


def margin(s,k):
    return .5+s.gather(2,k[:,None,None].expand(-1,2,1)).squeeze(2)-s.amax(2)


def basis(train,arcs,indices,K):
    """One kernel per unique targeted edge. Use a common neighbor count across systems."""
    c,inv = torch.unique(arcs[:,3],dim=0,return_inverse=True)
    r = torch.cat([torch.cdist(z,train).kthvalue(min(24,len(train)),dim=1).values
                   for z in c.split(256)])
    extent = (arcs-c[inv,None]).norm(dim=2).amax(1)
    r = r.scatter_reduce(0,inv,extent,'amax').clamp_min(1.e-8)
    allowed = c.new_zeros(len(c),K)
    allowed[inv,indices] = 1.
    return c,r,allowed


def reachable(train,old,point,edge,j,neighbors=24):
    """Can a proposed winner extend a region that owns a nearby training sample?"""
    owner = old.argmax(1)
    found = []
    for u,a,k in zip(point.split(256),edge.split(256),j.split(256)):
        d = torch.cdist(u,train)
        d.scatter_(1,torch.stack([a,a+1],1),torch.inf)
        idx = d.topk(min(neighbors,len(train)-2),largest=False).indices
        found.append((owner[idx]==k[:,None]).any(1))
    return torch.cat(found)


def variation(old,edges,budget):
    """Protect temporal order of pairwise score differences near possible switches."""
    close = old.amax(1,keepdim=True)-old<.5+budget
    active = close[edges]|close[edges+1]
    e,i,j = torch.where((active[:,:,None]&active[:,None,:]).triu(1))
    left = edges[e]
    def slope(u):
        return (u[left+1,i]-u[left+1,j])-(u[left,i]-u[left,j])
    limit = .5*slope(old).abs()
    return lambda delta:(slope(delta).abs()-limit).relu().square().sum()


def optimize(archive,group,all_roots,budget,guard,steps,*,edges=None,nearby=False,block=None):
    k,p,s,e,ids,t = group
    r,b,j = targets(group,budget)
    train,old,error = archive
    K = old.size(-1)
    if nearby and len(r):
        keep = reachable(train,old,p[r,b,0],ids[r,b],j)
        r,b,j = r[keep],b[keep],j[keep]
    if not len(r):
        return (train[:0],train[:0,0],train.new_empty((0,K)),budget),dict(targets=0,kernels=0)
    u,initial,index = p[r,b],s[r,b],k[r]
    c,w,allowed = basis(train,u,index,K)
    def op(a):
        if block is None:
            return features(a,c,w).float()
        return torch.cat([features(q,c,w).float() for q in a.split(block)])
    anchors = op(train)
    points = op(u.flatten(0,1))
    where,original,labels = all_roots
    roots = op(where)
    old,original,initial = map(lambda a:a.float(),(old,original,initial))
    fail = error>.05
    old_gap = old.amax(1,keepdim=True)-old
    old_margin = margin(original,labels).amin(1)
    inactive = old_margin<=0
    penalty = variation(old,edges,budget) if edges is not None else None
    A = allowed.float()
    v = torch.zeros_like(A,requires_grad=True)
    opt = torch.optim.Adam([v],lr=.04)
    def shift(B):
        return budget*torch.expm1(-(B@(v*A)))
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        pred = initial+shift(points).reshape_as(initial)
        take = lambda q:pred.gather(2,q[:,None,None].expand(-1,pred.size(1),1)).squeeze(2)
        # Remove k at all six sites and retain one common accurate winner.
        exclusion = (.52+take(index)-take(j)).relu().amax(1)
        landing = (pred.amax(2)-take(j)).amax(1)
        loss = (exclusion.square()+landing.square()).mean()
        delta = shift(anchors)
        loss = loss+.02*delta.square().sum(1).mean()+.001*(v*A).square().sum()/len(c)
        if guard:
            # Protect old margins to inaccurate experts up to the support boundary.
            scores = old+delta
            short = (old_gap.clamp_max(.5)+scores-scores.amax(1,keepdim=True)).relu()
            damage = (short.square()*fail).sum()/len(train)
            new = original+shift(roots).reshape_as(original)
            diff = margin(new,labels).amin(1)-old_margin.clamp_min(-.05)
            leak = (diff.relu().square()*inactive).sum()/len(r)
            loss = loss+20.*damage+4.*leak
        if penalty is not None:
            loss = loss+4.*penalty(delta)/len(r)
        loss.backward()
        opt.step()
        with torch.no_grad():
            v.clamp_(0.,6.)
    weights = (v.detach()*A).to(c)
    if not torch.isfinite(weights).all():
        raise ArithmeticError('Nonfinite routing coefficients.')
    return (c,w,weights,budget),dict(targets=len(r),kernels=len(c))


def attach(base,params,*,limit=2.):
    net = copy.deepcopy(base)
    c,w,v,budget = params
    if not (0.<budget<=limit) or not ((v>=0)&torch.isfinite(v)).all() or not (w>0).all():
        raise ValueError('Invalid routing penalty.')
    net.moe.gate = Penalty(net.moe.gate,c,w,v,budget).to(next(net.parameters()))
    return net.eval()


def load(base,x,folder):
    saved = torch.load(OUT/folder/'gate.pth',map_location='cpu',weights_only=True)
    if saved['digest']!=identity(base,x):
        raise ValueError('Different source model or training points.')
    return dict(base=base,**{tag:attach(base,state) for tag,state in saved['gates'].items()})


def fit(cfg):
    if not cfg.train:
        raise ValueError('Only training trajectories allowed.')
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    net,_,x,scale,_,ds = inputs(cfg)
    unit = scale/math.sqrt(x.size(1))
    base = build(net,x,cfg.fit)['base'].double().eval().requires_grad_(False)
    (_,v), = tracks(cfg,x,ds)
    root = OUT/cfg.search
    meta = torch.load(root/'train.pth',map_location='cpu',weights_only=True)
    if meta['buffer']<2.:
        raise ValueError('Search buffer must cover the maximum score change.')
    packed,cache = load_cache(root,base,v,'train')
    group = conflicts(base,packed,cache,unit)
    train = packed[0]
    s,e = alternatives(base,train[:,None],unit)
    archive = train,s[:,0],e[:,0]
    all_roots = risk(base,packed,cache) if group is not None else None
    gates,records = {},[]
    variants = [('narrow',.5,True),('plain',2.,False),('guard',2.,True)]
    if cfg.coherent:
        variants = [(tag,2.,True) for tag in ('nearby','slope','joint')]
    for tag,budget,guard in variants:
        if group is not None:
            parameters,row = optimize(archive,group,all_roots,budget,guard,cfg.steps,
                                      edges=packed[1] if tag in ('slope','joint') else None,
                                      nearby=tag in ('nearby','joint'))
        else:
            parameters = (train[:0],train[:0,0],s.new_empty(0,s.size(-1)),budget)
            row = dict(targets=0,kernels=0)
        gates[tag] = tuple(q.cpu() if torch.is_tensor(q) else q for q in parameters)
        record = dict(tag=tag,roots=0 if group is None else len(group[0]),**row)
        print(record,flush=True)
        records.append(record)
    torch.save(dict(digest=identity(base,x),gates=gates),dest/'gate.pth')
    table(dest/'fit.csv',records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--search',required=True)
    p.add_argument('--steps',type=int,default=200)
    p.add_argument('--coherent',action='store_true')
    fit(options(p))
