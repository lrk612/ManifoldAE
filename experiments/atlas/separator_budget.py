"""Prioritize near contact under a smaller inspection budget."""
import argparse
import math

import torch

from arc_search import pack
from connected_fit import inputs
from corridor_eval import restore
from coverage_probe import checkpoint
from pilot import OUT
from readout_eval import splits
from report import table
from separator_geom import candidates,nearest,observe
from separator_rank import contains,keys,mine,readings
from separator_scope import extend
from step_eval import arguments


def distances(x,y,witness=False):
    """Minimum reconstruction distance on the four pairs of half-edges."""
    if x.shape!=y.shape or x.ndim!=4 or x.shape[1:3]!=(2,3):
        raise ValueError('Expected paired triples of equal shape.')
    costs,scales = [],[]
    for a in (0,1):
        for b in (0,1):
            def piece(p):
                return torch.stack([p[:,0,a:a+2],p[:,1,b:b+2]],1)
            t = nearest(piece(y))
            def separation(q):
                v,w = piece(q).unbind(2)
                i,j = (v+t[...,None]*(w-v)).unbind(1)
                return (i-j).norm(dim=1)
            costs.append(separation(y))
            scales.append(separation(x))
    cost,j = torch.stack(costs,1).min(1,keepdim=True)
    span = torch.stack(scales,1).gather(1,j)
    if witness:
        return j[:,0],cost[:,0],span[:,0]
    limit = (x[:,1,None]-x[:,0,:,None]).norm(dim=3).amax((1,2))
    if (span<=0).any():
        raise ArithmeticError('Input segments are not separated.')
    return torch.stack([cost[:,0],cost[:,0]/limit,(cost/span)[:,0]],1)


LABELS = ('distance','strength','order','closest','lower','matched')


@torch.no_grad()
def assess(net,packed,observed,initial):
    x,ids,_ = packed
    pair,k,n,d,h = candidates(net,observed)
    key = keys(k,ids[pair],len(x))
    keep = ~contains(initial['all'],key)
    pair,k,n,d,key = (p[keep] for p in (pair,k,n,d,key))
    q = d.new_empty((len(k),len(LABELS)))
    for j,expert in enumerate(net.moe.experts):
        for i in torch.where(k==j)[0].split(2048):
            if len(i):
                ab = pair[i]
                sample,v = observed[0][ab],h[ab]
                r = readings(net,expert,sample,v,n[i],d[i])
                y = net.autoencoder.decode(expert(v.flatten(0,2))[0]).view_as(sample)
                q[i] = torch.cat([r[:,[0,-2,-1]],distances(sample,y)],1)
    if not torch.isfinite(q).all():
        raise ArithmeticError('Invalid scores.')
    return key,q


def curves(before,after,forecast):
    key,q = forecast
    rows = []
    for exc in ('all','halo'):
        take = ~contains(before[exc],key)
        fresh = after['inside'][~contains(before[exc],after['inside'])]
        positive = contains(fresh,key[take])
        for name,v in zip(LABELS,q[take].T):
            labels = positive[v.argsort(stable=True)]
            for denom in (1000,100,10):
                count = max(1,len(labels)//denom)
                rows.append(dict(exclusion=exc,metric=name,denom=denom,eligible=len(labels),
                                 new=len(fresh),covered=int(positive.sum()),budget=count,
                                 hits=int(labels[:count].sum())))
    return rows


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    base,_,x,scale,_,ds = inputs(cfg)
    early = restore(cfg,base,'grow').double()
    final = restore(cfg,base,'grow')
    final.load_state_dict(checkpoint(OUT/cfg.after/'grow_none'/f'{cfg.name}.pth')['model'])
    final.double()
    unit = scale/math.sqrt(x.size(1))
    data = []
    for name,v in splits(cfg,ds):
        if name=='standard':
            continue
        paths = [v.double()]
        packed = pack(paths)
        before = mine(early,x.double(),packed,unit)
        bank = extend(early,packed,paths,unit,observe(packed,paths,unit))
        forecast = assess(early,packed,bank,before)
        after = mine(final,x.double(),packed,unit)
        rr = curves(before,after,forecast)
        print(name,rr[17],flush=True)
        data.extend(dict(split=name,**r) for r in rr)
    table(dest/'search.csv',data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--after',required=True)
    run(arguments(parser=p))
