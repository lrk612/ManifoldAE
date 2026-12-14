"""Training-only pairs of short arcs and matched candidate receivers."""
import argparse
import math

import torch

from arc_search import pack
from connected_fit import inputs
from corridor_eval import restore
from pilot import OUT
from rank_core import frames,geometry
from report import table
from scale_data import training
from separator_budget import distances
from separator_contact import half_edges
from separator_geom import candidates,nearest,observe
from separator_rank import ranks
from separator_scope import extend
from step_eval import arguments


def receivers(s,e):
    """Each edge nominates one alternative by worst error and worst logit deficit."""
    if s.ndim!=3 or s.shape!=e.shape or s.size(1)!=3 or s.size(2)<2:
        raise ValueError('Expected three gate/error rows per edge.')
    top,who = s.max(2)
    k = who[:,1]
    ok = (who==k[:,None]).all(1)
    delta = (top[:,:,None]-s).amax(1)
    worst = e.amax(1)
    cost = (worst/.05+delta).scatter(1,k[:,None],torch.inf)
    value,j = cost.min(1)
    row = torch.arange(len(j),device=s.device)
    return k,ok,j,value,delta[row,j],worst[row,j]


def minimum(pair,q,n):
    """At most one closest approach per departing edge, with deterministic tie breaking."""
    i = pair[:,0]
    v = q.new_full((n,),torch.inf).scatter_reduce_(0,i,q,'amin')
    ids = torch.arange(len(q),device=i.device)
    idx = torch.where(q==v[i],ids,len(q))
    pick = i.new_full((n,),len(q)).scatter_reduce_(0,i,idx,'amin')
    return pick[pick<len(q)]


def stratify(k,features):
    # Quantile bins within the original expert, before evaluating the rank score.
    group = k.clone()
    for col,bins in zip(features,(3,3,2,2,2)):
        group = group*bins+(bins*ranks(col,k)).long()
    return group


def draws(risk,group,seed):
    if risk.shape!=group.shape or risk.ndim!=1 or not torch.isfinite(risk).all():
        raise ValueError('Invalid risk scores.')
    _,inv,count = group.unique(return_inverse=True,return_counts=True)
    rng = torch.Generator().manual_seed(seed)
    random = torch.rand(len(risk),generator=rng).to(risk.device)
    # Same number in each stratum. Each random arm samples without replacement.
    quota = torch.where(count>=2,(count//4).clamp_min(1),0)
    def select(value):
        ids = torch.where(ranks(value,group)<quota[inv].double()/count[inv])[0]
        if len(ids)!=int(quota.sum()):
            raise ArithmeticError('Different candidate budget.')
        return ids[group[ids].argsort(stable=True)]
    return dict(high=select(-risk),random=select(random),low=select(risk))


def closest_w(x,y):
    part,cost,span = distances(x,y,witness=True)
    t = nearest(half_edges(y,part))
    a,b = half_edges(x,part).unbind(2)
    i,j = (a+t[...,None]*(b-a)).unbind(1)
    return j-i,cost/span,span


def increment(basis,w):
    """Increment in the minimum sum of squared projection errors, independent of chart units."""
    return geometry(basis,w)['extra']


@torch.no_grad()
def build(net,runs,unit):
    packed = pack(runs)
    obs = extend(net,packed,runs,unit,observe(packed,runs,unit))
    a,k,_,_,h = candidates(net,obs)
    samples = obs[0]
    # Compare both ends, including the midpoint, against every receiving expert.
    flat = h.flatten(0,1)
    err = []
    for m in net.moe.experts:
        pred = torch.cat([net.autoencoder.decode(m(p)[0]) for p in flat.split(4096)])
        err.append((pred.view_as(samples)-samples).norm(dim=2)*unit)
    score = net.moe.gate(flat).unflatten(0,(-1,3))
    owner,ok,next_k,cost,gap,error = receivers(score,torch.stack(err,2))
    keep = (ok[a]&(owner[a]==k[:,None])).all(1)
    pair = a[keep]
    # The other edge keeps its teacher. Direct the transfer toward the cheaper endpoint.
    swap = cost[pair[:,0]]>cost[pair[:,1]]
    pair = torch.where(swap[:,None],pair.flip(1),pair)
    q = h.new_empty(len(pair))
    w = h.new_empty((len(pair),samples.size(2)))
    length = h.new_empty(len(pair))
    for j,m in enumerate(net.moe.experts):
        for i in torch.where(owner[pair[:,0]]==j)[0].split(2048):
            if len(i):
                ij = pair[i]
                x = samples[ij]
                y = net.autoencoder.decode(m(h[ij].flatten(0,2))[0]).view_as(x)
                w[i],q[i],length[i] = closest_w(x,y)
    pick = minimum(pair,q,len(h))
    pair,q,w,length = pair[pick],q[pick],w[pick],length[pick]*unit
    i,j = pair.unbind(1)
    k = owner[i]
    speed = (samples[pair,0]-samples[pair,2]).norm(dim=2).mean(1)*unit
    group = stratify(k,[q,length,error[i],gap[i],speed])
    print('directed pairs',len(pair),flush=True)
    # Use the original training frames as the sole PCA reference, never the later roots.
    d = net.moe.experts[0].encoder[-1].out_features
    ids,local = pair.unique(return_inverse=True)
    scores = []
    for width in (16,64):
        basis,_ = frames(packed[0],samples[ids,1],d,width)
        scores.append(torch.cat([increment(basis[b],v) for b,v in zip(local.split(2048),w.split(2048))]))
    risk = torch.minimum(*scores)
    selected = draws(risk,group,328)
    if not len(selected['high']):
        raise ValueError('No comparable groups.')
    return dict(x=samples.float(),h=h.float(),pair=pair,k=k,j=next_k[i],risk=risk,q=q,
                length=length,err=error[i],gap=gap[i],speed=speed,group=group,**selected)


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    base,_,x,scale,_,_ = inputs(cfg)
    net = restore(cfg,base,'grow_wide').double()
    unit = scale/math.sqrt(x.size(1))
    runs = [p.to(x.device,torch.double) for p in training(cfg,x,tracks_only=True)]
    bank = build(net,runs,unit)
    rows = []
    for key in ('high','random','low'):
        ids = bank[key]
        stats = {t:float(bank[t][ids].median()) for t in ('risk','q','length','err','gap','speed')}
        rows.append(dict(arm=key,total=len(bank['k']),n=len(ids),**stats,
                         ready=int((bank['err'][ids]<.05).sum()),
                         common=int(torch.isin(ids,bank['high']).sum())))
        print(rows[-1],flush=True)
    table(dest/'bank.csv',rows)
    # Store indices only. Reconstruct observations and frozen features at training time.
    small = {k:v.cpu() for k,v in bank.items() if k not in ('x','h')}
    torch.save(dict(name=cfg.name,start=cfg.start,models=cfg.models,bank=small),dest/'selected.pth')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    run(arguments(parser=p))
