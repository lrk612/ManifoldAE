"""Solve a joint edge assignment on the training crossing graph and fit a smooth gate."""
import argparse
import math

import torch

from arc_access import alternatives,conflicts
from arc_gate import risk
from arc_search import knots,options,tracks
from connected_fit import inputs
from patch_assign import solve
from pilot import OUT
from receiver_fit import signature
from receiver_offer import choose as targets,optimize
from receiver_sites import archive
from report import table
from scale_fit import build
from segment_route import attach
from segment_select import losses
from verify import encode


def domain(scores,errors):
    """All candidate owners must work over the complete sampled edge."""
    if scores.shape!=errors.shape or not torch.isfinite(scores).all() or not torch.isfinite(errors).all():
        raise ValueError('Inconsistent model outputs.')
    return scores.amax(-1,keepdim=True)-scores,errors


def assign(net,packed,cache,buffer,unit):
    points,ids,data = packed
    sites,_,labels = buffer
    pair = torch.cat([p for p,_ in cache])
    edges,local = torch.unique(pair,sorted=True,return_inverse=True)
    local = local.reshape_as(pair)
    # Compress to all edges involved in the wide screen, including inactive roots.
    samples = knots(tuple(q[edges] for q in data),4)
    gap,err = domain(*alternatives(net,samples,unit))
    g,e = gap.amax(1),err.amax(1)
    a,b = domain(*alternatives(net,sites[:,None],unit))
    for full,value in ((g,a),(e,b)):
        index = local.reshape(-1,1).expand_as(value[:,0])
        full.scatter_reduce_(0,index,value[:,0],'amax')
    # .5 to displace a competing owner, plus .02 slack inside the score budget of 8.
    cost = (g/8.+e/.05).masked_fill((e>.05)|(g>=7.48),torch.inf)
    if not torch.isfinite(cost).any():
        raise ValueError('No usable edges.')
    i = torch.where(ids[edges].diff()==1)[0]
    neighbors = torch.stack([i,i+1],1)
    forbid = torch.cat([local,labels[:,None]],1)
    y,meta = solve(cost.cpu().numpy(),forbid.cpu().numpy(),neighbors.cpu().numpy(),penalty=.5)
    y = torch.as_tensor(y,device=ids.device)
    if ((y[local]==labels[:,None]).all(1)).any():
        raise ValueError('Collision retained in discrete plan.')
    ok = y>=0
    if not torch.isfinite(cost[ok,y[ok]]).all():
        raise ValueError('Ineligible assignment.')
    # Quantify how often independent least-cost choices collide.
    ind = cost.argmin(1).masked_fill(~cost.isfinite().any(1),-1)
    initial_bad = (ind[local]==labels[:,None]).all(1)
    plan = ids.new_full((len(points),),-1)
    plan[ids[edges]] = y
    return plan,dict(edges=len(edges),neighbors=len(i),forbidden=len(local),
                     no_candidate=int((ind<0).sum()),independent_bad=int(initial_bad.sum()),
                     jointly_covered=int((ok[local]).all(1).sum()),**meta)


def restrict(group,plan):
    """Keep the exact receiver loss, limiting its targets to the planned alternatives."""
    k,p,s,e,ids,t = group
    allowed = plan[ids][:,:,None,None]==torch.arange(s.size(3),device=ids.device)
    return k,p,s,e.masked_fill(~allowed,torch.inf),ids,t


def diagnostics(net,group,chosen):
    k,p,_,_,ids,_ = group
    r,b,j = targets(chosen)
    missing = len(k)-len(r)
    if not len(r):
        return dict(untargeted=missing,hits=0,contradictions=0)
    source = k[r]
    x = p[r,b]
    s = torch.cat([net.moe.gate(encode(net,a)) for a in x.flatten(0,1).split(512)])
    s = s.unflatten(0,x.shape[:2])
    wrong = (s.argmax(2)!=j[:,None]).any(1)
    gap = s.amax(2)-s.gather(2,source[:,None,None].expand(-1,s.size(1),1)).squeeze(2)
    hits = (~wrong)&(gap>=.5).all(1)
    rows = torch.unique(torch.stack((ids[r,b],j),1),dim=0)
    duplicate = rows[:,0].unique(return_counts=True)[1]>1
    return dict(untargeted=missing,hits=int(hits.sum()),contradictions=int(duplicate.sum()))


def run(cfg):
    if not cfg.train or cfg.sample:
        raise ValueError('Use training observations only.')
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    raw,_,x,scale,_,ds = inputs(cfg)
    net = build(raw,x,cfg.fit)['base'].double().eval().requires_grad_(False)
    unit = scale/math.sqrt(x.size(1))
    (_,v), = tracks(cfg,x,ds)
    packed,wide = archive(net,v,cfg.search,'train')
    points,edges,_ = packed
    paths = [u.double() for u in v]
    buffer = risk(net,packed,wide)
    group = conflicts(net,packed,wide,unit)
    if group is None:
        raise ValueError('This experiment requires active training crossings.')
    plan,meta = assign(net,packed,wide,buffer,unit)
    print(meta,flush=True)
    table(folder/'assignment.csv',[meta])
    s,e = alternatives(net,points[:,None],unit)
    gates,rows = {},[]
    for tag,chosen in [('independent',group),('coupled',restrict(group,plan))]:
        params,log = optimize(chosen,group,points,edges,s[:,0],e[:,0],buffer,cfg.steps)
        model = attach(net,params)
        before = diagnostics(model,group,chosen)
        stats,_ = losses(model,paths,unit,buffer[0],buffer[2])
        gates[tag] = tuple(a.cpu() for a in params)
        rec = dict(tag=tag,conflicts=len(group[0]),**log,**before,**stats)
        rows.append(rec)
        print(rec,flush=True)
    torch.save(dict(source=signature(net,x),gates=gates),folder/'arcs.pth')
    table(folder/'routing.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--search',required=True)
    p.add_argument('--steps',type=int,default=200)
    run(options(p))
