"""Necessary pointwise conditions for repairing a crossing with a fixed bank of experts."""
import argparse
import math

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import torch

from arc_access import alternatives,load_cache
from arc_gate import load
from arc_orbit import evaluate_orbits
from arc_search import options,positions,tracks
from connected_fit import inputs
from pilot import OUT
from report import table
from scale_fit import build
from verify import encode


def bounds(score,error,k):
    """Minimum span of score increments at either root to remove k and allow a winner.

    Only one side has to leave k. For a given substitute j, keep its score and
    decrease all others by the budget. Ties are allowed in this relaxation.
    """
    mask = torch.arange(score.size(-1),device=score.device)==k
    drop = (.5+score[...,k,None]-score).masked_fill(mask,torch.inf)
    cost = torch.maximum(drop,score.amax(-1,keepdim=True)-score)
    accurate = cost.masked_fill(error>.05,torch.inf)
    return cost.amin((1,2)),accurate.amin((1,2))


def ceilings(models,packed,cache,unit,exact=None):
    base = models['base']
    for k,(pair,t) in enumerate(cache):
        if not len(pair):
            continue
        x = positions(packed[2],pair,t) if exact is None else exact[k]
        s,e = alternatives(base,x.view(-1,2,x.size(-1)),unit)
        inside = (s.amax(2)-s[:,:,k]<.5).all(1)
        if not inside.any():
            continue
        p = x.view(-1,2,x.size(-1))[inside]
        h = encode(base,p.flatten(0,1))
        score,error = s[inside],e[inside]
        cost,fit = bounds(score,error,k)
        first = (score.argmax(2)==k).all(1)
        length = (p[:,0]-p[:,1]).norm(dim=1)*unit
        for tag,m in models.items():
            b = 0. if tag=='base' else m.moe.gate.budget
            out = m.moe.gate(h).reshape_as(score)
            off = out.amax(2)-out[:,:,k]>=.5
            good = error.gather(2,out.argmax(2,keepdim=True)).squeeze(2)<=.05
            removed,success = off.any(1),(off&good).any(1)
            if (removed&(cost>b+1.e-9)).any() or (success&(fit>b+1.e-9)).any():
                raise ArithmeticError('A routing change exceeded its necessary budget.')
            for subset,take in [('all',cost>0),('top',first),('far',length>.01)]:
                def count(f):
                    return int((take&f).sum())
                yield dict(tag=tag,expert=k,subset=subset,n=int(take.sum()),budget=b,
                           locked=count(cost>b),unfit=count(fit>b),never=count(torch.isinf(fit)),
                           removed=count(removed),accurate=count(success),both=count(removed&good.all(1)))


def adjacency(points,ids,degree=24):
    """Unweighted union of observed edges and the symmetrized observation neighbor graph."""
    seq = []
    for a in range(0,len(points),512):
        x = points[a:a+512]
        dist = torch.cdist(x,points,compute_mode='donot_use_mm_for_euclid_dist')
        dist[:,a:a+len(x)].fill_diagonal_(torch.inf)
        seq.append(dist.topk(degree,largest=False).indices.cpu())
    knn = torch.cat(seq).numpy()
    for k in (8,degree):
        left = np.r_[ids.cpu().numpy(),np.repeat(np.arange(len(points)),k)]
        right = np.r_[ids.cpu().numpy()+1,knn[:,:k].ravel()]
        graph = csr_matrix((np.ones(len(left),dtype=bool),(left,right)),shape=(len(points),)*2)
        yield k,graph.maximum(graph.T)


def connectivity(models,packed):
    points,ids,_ = packed
    base = models['base']
    h = torch.cat([encode(base,x) for x in points.split(1024)])
    scores = {tag:torch.cat([net.moe.gate(q) for q in h.split(1024)]).cpu().numpy()
              for tag,net in models.items()}
    for degree,graph in adjacency(points,ids):
        for tag,s in scores.items():
            owner = s.argmax(1)
            for role,mask in [('owner',owner[:,None]==np.arange(s.shape[1])),
                              ('support',s.max(1,keepdims=True)-s<.5)]:
                for k,use in enumerate(mask.T):
                    sub = graph[use][:,use]
                    parts,labels = connected_components(sub,directed=False)
                    left = int(use.sum())-int(np.bincount(labels).max()) if parts else 0
                    yield dict(tag=tag,role=role,expert=k,degree=degree,points=int(use.sum()),
                               pieces=parts,outside=left)


@torch.no_grad()
def run(cfg):
    raw,_,x,scale,_,ds = inputs(cfg)
    base = build(raw,x,cfg.fit)['base'].double()
    models = dict(base=base)
    for folder in cfg.weights:
        for tag,net in load(base,x,folder).items():
            if tag!='base':
                if tag in models:
                    raise ValueError('Duplicate routing variant.')
                models[tag] = net
    unit = scale/math.sqrt(x.size(1))
    folder = OUT/cfg.tag
    folder.mkdir(parents=True,exist_ok=False)
    limits,parts = [],[]
    for split,v in tracks(cfg,x,ds):
        packed,cache = load_cache(OUT/cfg.search,base,v,split)
        exact = None
        if cfg.name=='lorenz' and not cfg.train:
            cache,_,exact = evaluate_orbits(base,packed,cache,ds,split,unit)
        records = list(ceilings(models,packed,cache,unit,exact))
        limits.extend(dict(split=split,**r) for r in records)
        for tag in ('guard','slope'):
            data = [r for r in records if r['tag']==tag and r['subset']=='all']
            print(split,tag,*[sum(r[k] for r in data) for k in
                  ('n','locked','unfit','never','removed','accurate','both')],flush=True)
        parts.extend(dict(split=split,**r) for r in connectivity(models,packed))
    table(folder/'bounds.csv',limits)
    table(folder/'pieces.csv',parts)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',nargs='+',required=True)
    p.add_argument('--search',required=True)
    run(options(p))
