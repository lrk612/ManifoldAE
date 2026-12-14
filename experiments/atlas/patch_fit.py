"""Repair the decoder coefficients locally, then check the whole training chart."""
import argparse
import copy
import math

import torch

from arc_search import tracks
from landing_fit import pairs
from pilot import OUT
from report import table
from verify import encode
from weld_fit import config,prepare,restore,samples,saved,source
from weld_smooth import cap,membership
from weld_system import directions


def projected(A,r,delta,radius):
    """Nearest vector change to recover a fifth of the original positive slack."""
    old = r.norm(dim=1)
    value = r+delta
    now = value.norm(dim=1)
    limit = .8*radius+.2*old
    ids = (old<=radius)&(now>limit)
    correction = value[ids]*((limit[ids]/now[ids])-1.)[:,None]
    return A[ids],correction


def update(parts,ridge=.05):
    """Damped least squares after whitening both coefficient and constraint rows."""
    A,b = (torch.cat(x) for x in zip(*parts))
    if not len(A):
        return None
    size = A.norm(dim=1,keepdim=True).clamp_min(1.e-12)
    A,b = A/size,b/size
    H = A.T@A
    H.diagonal().add_(ridge)
    return torch.linalg.solve(H,A.T@b)


def metric(F,C,derivatives):
    """Measure change on training observations and the overlap of this chart."""
    H = F.T@F/len(F)
    H.diagonal().add_(.01/F.size(1))
    if len(C):
        H += C.T@C/len(C)
        for V in derivatives:
            H += V.T@V/len(C)
    return torch.linalg.cholesky(H)


def repair(net,F,x,y,C,obs,out,labels,W,L,length,rounds=16):
    # Optimize every output dimension, never infer a per-observation step.
    def white(B):
        return torch.linalg.solve_triangular(L,B.T,upper=False).T
    A,B = white(F),white(C)
    p = L.T@W
    r = y-x
    if len(C):
        before = membership(net,out).gather(1,labels)
    # Refresh after intermediate moves. The final cap separately scans every pair.
    active = pairs(x,r,A@p)
    for n in range(rounds):
        delta = A@p
        if n in (4,10):
            found = pairs(x,r,delta)
            active = torch.unique(torch.cat((active,found)),dim=0)
        parts = [projected(A,r,delta,length)]
        if len(active):
            i,j = active.T
            parts.append(projected(A[i]-A[j],r[i]-r[j],delta[i]-delta[j],
                                   (x[i]-x[j]).norm(dim=1)))
        if len(C):
            moved = B@p
            parts.append(projected(B,out-obs,moved,length))
            lost = (before&~membership(net,out+moved).gather(1,labels)).any(1)
            parts.append((B[lost],-.75*moved[lost]))
        step = update(parts)
        if step is None:
            # The last projection may have activated pairs outside the current set.
            found = pairs(x,r,delta)
            if not len(found):
                break
            active = found
            continue
        p = p+step
    W = torch.linalg.solve_triangular(L.T,p,upper=True)
    if not torch.isfinite(W).all():
        raise ArithmeticError('Invalid decoder correction.')
    return W


def site(net,k,model,obs,Q):
    def design(x):
        z = net.moe.experts[k].encoder(encode(net,x))
        return model.design(z)
    if not len(obs):
        return obs.new_empty(0,len(model.c)),obs,[]
    C = design(obs)
    z = net.moe.experts[k].encoder(encode(net,obs))
    out = net.autoencoder.decode(net.moe.experts[k].decoder(z))
    J = [torch.func.jvp(design,(obs,),(v,))[1] for v in Q.unbind(1)]
    return C,out,J


@torch.no_grad()
def fit(net,runs,models,unit):
    train,pts,pair,tie,_ = samples(net,runs)
    systems = prepare(net,train,pts,pair,96)
    length = .05/unit
    d = systems[0][1].size(1)
    Q = torch.nn.functional.normalize(directions(train,pts,d),dim=2)*(length/math.sqrt(d))
    if len(models)!=len(systems):
        raise ValueError('Missing chart.')
    results = {tag:[] for tag in ('local','limited','jet','protected')}
    rows = []
    for k,(m,state) in enumerate(zip(models,systems)):
        layer,z,x,y,idx,_ = state
        if not all(torch.allclose(getattr(m,name),getattr(layer,name),atol=1.e-10,rtol=1.e-10) for name in ('c','W','width','mean')):
            raise ValueError('Different kernel centers or training coordinates.')
        C,out,J = site(net,k,m,pts[idx],Q[idx])
        F = m.design(z)
        before = m(z)
        rms = lambda v:float(v.norm()*unit/math.sqrt(len(v)))
        for raw,safe,axes in (('local','limited',[]),('jet','protected',J)):
            W = repair(net,F,x,y,C,pts[idx],out,pair[idx],m.coef,metric(F,C,axes),length)
            model = copy.deepcopy(m)
            model.coef.copy_(W)
            step,risk = cap(net,k,state,model,pts,pair,length)
            for tag,alpha in ((raw,1.),(safe,step)):
                u = copy.deepcopy(model)
                u.coef.mul_(alpha)
                results[tag].append(u)
                delta = u(z)
                rows.append(dict(tag=tag,expert=k,n=len(x),d=d,centers=len(m.c),
                                 contacts=len(idx),ties=int(tie[idx].sum()),step=alpha,risk=risk,
                                 before=rms(y-x),after=rms(y+delta-x),change=rms(delta),
                                 deviation=rms(delta-before)))
            print(k,safe,risk,round(step,6),flush=True)
    return results,rows


@torch.no_grad()
def run(cfg):
    if not cfg.train or cfg.sample:
        raise ValueError('Training points only.')
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    net,x,scale,_,ds = source(cfg)
    (_,v), = tracks(cfg,x,ds)
    models = restore(net,x,cfg.maps)['secant']
    maps,rows = fit(net,[p.double() for p in v],models,scale/math.sqrt(x.size(1)))
    torch.save(saved(net,x,maps),folder/'maps.pth')
    table(folder/'fit.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--maps',required=True)
    run(config(p))
