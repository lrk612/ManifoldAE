"""Necessary score-gap tests for removing each active training collision."""
import argparse
import math

import torch

from arc_access import alternatives
from arc_gate import margin,risk
from arc_search import options,tracks
from connected_fit import inputs
from pilot import OUT
from receiver_fit import signature
from receiver_sites import archive
from report import table
from reserve_route import raw_scores
from ribbon_fit import gain,kernel
from ribbon_limit import inactive,inequalities,shared
from scale_fit import build
from segment_calibrate import sites
from segment_select import load as selected


def upper(target,guard):
    """Each row of guard has the same ordered pair of experts as the target.

    For any feasible V, a.V <= b + |a-h|_1 for h.V <= b and |V|_inf <= 1.
    Take the best individual witness and the bound from the coefficient box.
    """
    g,h,b = guard
    p,q = target
    limit = p.abs().sum(1)+q.abs().sum(1)
    for u,v,t in zip(g.split(512),h.split(512),b.split(512)):
        if not len(u):
            continue
        diff = torch.cdist(p,u,p=1.)+torch.cdist(q,v,p=1.)
        limit = torch.minimum(limit,(diff+t).amin(1))
    return limit


def possible(scores,k,A,U,groups):
    """One bit per end and possible rival. No assumptions on which rival actually wins."""
    src = scores.gather(1,k[:,None])
    need = .5+src-scores
    box = (U+U.gather(1,k[:,None]))*A.sum(1,keepdim=True)
    free = box+1.e-8>=need
    free.scatter_(1,k[:,None],False)
    bounds = [free.clone() for _ in groups]
    rows,cols = torch.where(free)
    for a,j in torch.stack((k[rows],cols),1).unique(dim=0).tolist():
        idx = torch.where((k==a)&free[:,j])[0]
        target = A[idx]*U[idx,j,None],A[idx]*U[idx,a,None]
        for valid,(B,left,right,p,q,b) in zip(bounds,groups):
            match = (left==j)&(right==a)
            if not match.any():
                continue
            guard = B[match]*p[match,None],B[match]*q[match,None],b[match]
            valid[idx,j] = upper(target,guard)+1.e-8>=need[idx,j]
    return [free]+bounds


def summary(scores,labels,A,U,error,walls):
    candidates = possible(scores,labels,A,U,walls)
    result = []
    for tag,valid in zip(('box','release','tie','ordered'),candidates):
        either = valid.view(len(labels)//2,-1).any(1)
        # A successful removal needs an accurate winner on the exit side and
        # at least one accurate decoder on the other side as well.
        both = (error<=.05).any(1).view(-1,2).all(1)
        accurate = (valid&(error<=.05)).view(len(labels)//2,-1).any(1)&both
        result.append(dict(tag=tag,live=len(either),blocked=int((~either).sum()),
                           no_handoff=int((~accurate).sum()),choices=int(valid.sum())))
    return result


@torch.no_grad()
def run(cfg):
    if not cfg.train or cfg.sample:
        raise ValueError('Require training observations only.')
    raw,_,x,scale,_,ds = inputs(cfg)
    base = build(raw,x,cfg.fit)['base'].double().eval().requires_grad_(False)
    net = selected(base,x,cfg.routes,cfg.calib)['normal']
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    (_,paths), = tracks(cfg,x,ds)
    runs = [v.double() for v in paths]
    unit = scale/math.sqrt(x.size(1))
    packed,cache = archive(base,paths,cfg.search,'train')
    pts,raw,k = risk(base,packed,cache)
    old = raw_scores(net,pts).view_as(raw)
    state = torch.load(OUT/cfg.weights/'release.pth',map_location='cpu',weights_only=True)
    if signature(net,x)!=state['source']:
        raise ValueError('Different original model.')
    basis = tuple(q.to(x.device) for q in state['basis'])
    def B(u):
        return torch.cat([kernel(t,*basis) for t in u.split(1024)])
    U = gain(old,raw).flatten(0,1)
    A = B(pts)
    before = inequalities(A,U,inactive(old,k))
    event = sites(net,runs,unit)
    walls = [before]
    if event is None:
        walls.extend((before,before))
    else:
        obs,ij,y,tie = event
        v = torch.cat((obs[:,None],y),1).flatten(0,1)
        s = raw_scores(net,v)
        P = B(v)
        g = gain(s,raw_scores(base,v))
        r,l,m,b = shared(s,ij.repeat_interleave(3,0))
        for take in (tie[r//3],torch.ones_like(r,dtype=torch.bool)):
            new = inequalities(P,g,(r[take],l[take],m[take],b[take]))
            walls.append(tuple(torch.cat(pair) for pair in zip(before,new)))
    live = margin(old,k).amin(1)>0
    use = live.repeat_interleave(2)
    _,err = alternatives(base,pts[use,None],unit)
    labels = k[live].repeat_interleave(2)
    s = old.flatten(0,1)[use]
    results = summary(s,labels,A[use],U[use],err[:,0],walls)
    for r in results:
        tag = r['tag']
        V = state['weights']['penalty' if tag=='box' else tag].to(A)
        if (V.abs()>1.).any():
            raise ValueError('Score correction exceeds its box.')
        value = s+U[use]*(A[use]@V)
        gone = ~((value.amax(1)-value.gather(1,labels[:,None]).flatten()<.5).view(-1,2).all(1))
        accurate = (err[:,0].gather(1,value.argmax(1,keepdim=True))<=.05).view(-1,2).all(1)
        r.update(removed=int(gone.sum()),handoff=int((gone&accurate).sum()))
        if r['removed']>r['live']-r['blocked'] or r['handoff']>r['live']-r['no_handoff']:
            raise ArithmeticError('A measured change exceeds the theoretical ceiling.')
        print(r,flush=True)
    table(folder/'ceiling.csv',results)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('routes','calib','search','weights'):
        p.add_argument('--'+key,required=True)
    run(options(p))
