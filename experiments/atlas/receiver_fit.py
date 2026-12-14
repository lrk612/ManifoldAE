"""Fit receiving decoders in the original d coordinates, before re-estimating routes."""
import argparse
import math

import torch
from torch import nn

from arc_access import alternatives,conflicts,feasibility
from arc_gate import features,targets
from arc_search import knots,options,tracks
from chart_regression import centers,install
from connected_fit import inputs
from pilot import OUT
from receiver_match import match
from receiver_sites import archive
from report import table
from scale_fit import build,identity
from verify import encode


def propose(group):
    """One side per conflict. Prefer a stable alternative after suppressing the source."""
    k,p,s,e,ids,t = group
    old = s.gather(3,k[:,None,None,None].expand(-1,2,s.size(2),1))
    cost = (torch.maximum(s.amax(3,keepdim=True),old+.5)-s).amax(2)
    other = s.scatter(3,k[:,None,None,None].expand(-1,2,s.size(2),1),-torch.inf)
    stable = (other.argmax(3,keepdim=True)==torch.arange(s.size(3),device=s.device)).all(2)
    score = e.amax(2)/.05+cost/8.+(~stable).to(s)
    score.scatter_(2,k[:,None,None].expand(-1,2,1),torch.inf)
    best = score.flatten(1).argmin(1)
    chosen = ids.gather(1,(best//s.size(3))[:,None]).flatten()
    return torch.unique(torch.stack([k,best%s.size(3),chosen],1),dim=0).unbind(1)


class Extension(nn.Module):
    """A smooth correction to one inverse. Only z is passed at prediction time."""
    def __init__(self,mean,W,c,r,coef):
        super().__init__()
        for key,val in dict(mean=mean,W=W,c=c,r=r,coef=coef).items():
            self.register_buffer(key,val)

    def forward(self,z):
        if not len(self.c):
            return z.new_zeros((len(z),self.coef.size(1)))
        return features((z-self.mean)@self.W,self.c,self.r)@self.coef


def regression(z,target,primary,max_centers=96):
    """Ridge fit on additional sites, with a penalty on changes inside the source support."""
    d = z.size(1)
    if len(primary)<=d:
        raise ValueError('Missing original chart support.')
    mean = primary.mean(0)
    vals,U = torch.linalg.eigh((primary-mean).T@(primary-mean)/len(primary))
    W = U*vals.clamp_min(max(1.e-10,float(vals[-1])*1.e-7)).rsqrt()
    if not len(z):
        return Extension(mean,W,z,z.new_empty(0),target)
    p,u = (primary-mean)@W,(z-mean)@W
    c = centers(u,min(max_centers,max(1,(len(u)+7)//8)))
    if not len(c):
        c = u[:1]
    distance = torch.cdist(c,torch.cat([p,u]))
    r = distance.kthvalue(min(16,distance.size(1)),dim=1).values.clamp(.02,.5)
    fit,anchor = features(u,c,r),features(p,c,r)
    gram = fit.T@fit+4.*(anchor.T@anchor)
    gram.diagonal().add_(.1)
    coef = torch.linalg.solve(gram,fit.T@target)
    if not torch.isfinite(coef).all():
        raise ArithmeticError('Nonfinite receiving weights.')
    return Extension(mean,W,c,r,coef)


def learn(base,train,targets,unit):
    h = encode(base,train)
    s = base.moe.gate(h)
    layers,records = [],[]
    for k,(expert,u) in enumerate(zip(base.moe.experts,targets)):
        mask = s.amax(1)-s[:,k]<.5
        z = expert.encoder(h[mask])
        codes = torch.cat([expert.encoder(encode(base,a)) for a in u.split(1024)]) if len(u) else z[:0]
        residual = u-base.autoencoder.decode(expert.decoder(codes)) if len(u) else u
        layer = regression(codes,residual,z)
        diff = layer(z).norm(dim=1)*unit
        before = residual.norm(dim=1)*unit
        after = (residual-layer(codes)).norm(dim=1)*unit
        layers.append(layer)
        records.append(dict(expert=k,points=len(u),primary=len(z),centers=len(layer.c),
                            shift=float(diff.square().mean().sqrt()),max_shift=float(diff.max()),
                            before=int((before>.05).sum()),after=int((after>.05).sum())))
    return layers,records


def signature(net,x):
    return dict(digest=identity(net,x),strengths=[e.encoder.strength for e in net.moe.experts])


def load_receivers(base,x,folder):
    state = torch.load(OUT/folder/'decoder.pth',map_location='cpu',weights_only=True)
    if signature(base,x)!=state['signature']:
        raise ValueError('Changed source encoder or training observations.')
    result = dict(base=base)
    for tag,values in state['layers'].items():
        layers = [Extension(**{k:q.to(x.device) for k,q in v.items()}) for v in values]
        result[tag] = install(base,layers,x.size(1))
    return result


def coverage(group,tag):
    k,p,s,e,ids,t = group
    center,edge,gap,price = feasibility(k,s,e)
    rows = []
    for b in (2.,4.,8.,16.):
        eligible = price.amin((1,2))<=b
        r,_,_ = targets(group,b)
        rows.append(dict(tag=tag,budget=b,n=len(k),point=int(center.any((1,2)).sum()),
                         edge=int(edge.any((1,2)).sum()),affordable=int(eligible.sum()),targets=len(r)))
    return rows


@torch.no_grad()
def train(cfg):
    if not cfg.train:
        raise ValueError('Only training archives are allowed.')
    folder = OUT/cfg.tag
    folder.mkdir(parents=True,exist_ok=False)
    net,_,x,scale,ts,ds = inputs(cfg)
    unit = scale/math.sqrt(x.size(1))
    base = build(net,x,cfg.fit)['base'].double()
    (_,v), = tracks(cfg,x,ds)
    packed,cache = archive(base,v,cfg.search,'train')
    points,ids,data = packed
    group = conflicts(base,packed,cache,unit)
    if group is None:
        raise ValueError('No training crossings to pair.')
    src,dst,left = propose(group)
    samples = knots(data,4)
    s,e = alternatives(base,samples,unit)
    chosen,control,stats = match(ids,points,s,e,src,dst,left,group[4].flatten())
    table(folder/'match.csv',[stats])
    print('pairs',len(chosen),len(left),flush=True)
    category = dst[chosen]
    def subset(rows,k):
        which = rows[category==k]
        return samples[torch.searchsorted(ids,which)].flatten(0,1)
    # A dimension-independent comparison fits the best non-owner at each observed frame.
    logit,err = alternatives(base,points[:,None],unit)
    owner = logit[:,0].argmax(1,keepdim=True)
    backup = err[:,0].scatter(1,owner,torch.inf).argmin(1)
    layers,fit,counts = {},[],coverage(group,'base')
    K = range(s.size(2))
    for tag,sites in [('target',[subset(left[chosen],k) for k in K]),
                      ('control',[subset(control,k) for k in K]),
                      ('frame',[points[backup==k] for k in K])]:
        new,records = learn(base,points,sites,unit)
        fit.extend(dict(tag=tag,**r) for r in records)
        layers[tag] = [layer.cpu().state_dict() for layer in new]
        model = install(base,[q.to(x.device) for q in new],x.size(1))
        values = coverage(conflicts(model,packed,cache,unit),tag)
        counts.extend(values)
        print(tag,values[2],flush=True)
    torch.save(dict(signature=signature(base,x),layers=layers),folder/'decoder.pth')
    table(folder/'fit.csv',fit)
    table(folder/'coverage.csv',counts)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--search',required=True)
    train(options(p))
