"""Fit an interior chart update with a per-chart reconstruction cap and replay."""
import argparse
import math
from typing import NamedTuple

import torch

from arc_gate import features
from arc_search import options,pack,tracks
from chart_step import decode_frame
from connected_fit import inputs
from edge_fit import interior
from edge_flow import inverse_system,neighbors,speed,velocity_system
from landing_fit import fraction
from latent_probe import normalize
from pilot import OUT
from receiver_fit import signature
from report import table
from scale_fit import build
from spatial_fit import margins
from trust_pairs import scan
from trust_solve import Budget,planes
from verify import encode


TAGS = ('budget','ray','project')


class Trial(NamedTuple):
    coef: torch.Tensor
    residual: torch.Tensor
    points: torch.Tensor
    pairs: torch.Tensor
    stats: dict
    rms_ok: bool

    def valid(self):
        return self.rms_ok and not len(self.points) and not self.stats['lost']


def inspect(x,old,r,unit,coef):
    if not torch.isfinite(r).all():
        raise ArithmeticError('Nonfinite nonlinear reconstruction.')
    bad = torch.where((old.norm(dim=1)*unit<=.05)&(r.norm(dim=1)*unit>.05))[0]
    counts,pairs = scan(x,dict(base=old,trial=r),limit=192)['trial']
    return Trial(coef,r,bad,pairs,counts,bool(r.norm()<=old.norm()))


def shorten(trial,replay,x,old,unit):
    """Predict a safe fraction using chords, then check the actual nonlinear map."""
    alpha = 1.
    for _ in range(5):
        if trial.valid():
            return trial,alpha
        d = trial.residual-old
        i,j = trial.pairs.T
        p = trial.points
        step = min(fraction(old[p],d[p],.05/unit),
                   fraction(old[i]-old[j],d[i]-d[j],(x[i]-x[j]).norm(dim=1)))
        if not trial.rms_ok:
            step = min(step,fraction(old.reshape(1,-1),d.reshape(1,-1),old.norm()))
        step = min(.8,.9*step)
        alpha *= step
        if alpha<1.e-9:
            break
        trial = replay(trial.coef*step)
    if trial.valid():
        return trial,alpha
    # Record exact fallback separately; it is not an improvement.
    return replay(torch.zeros_like(trial.coef)),0.


def fit_chart(net,k,x,ids,unit,frozen):
    expert = net.moe.experts[k]
    h = encode(net,x)
    z = expert.encoder(h)
    mean,W = normalize(x,z)
    W = W*unit
    inv = torch.linalg.inv(W)
    q = (z-mean)@W
    c,w = (frozen[key].to(x) for key in ('c','w'))
    F = features(x,c,w)
    factor = interior(net.moe.gate(h),k)
    A = factor*F
    i = torch.where(ids[1:]-ids[:-1]==1)[0]
    j = i+1
    graph = neighbors(.5*(q[i]+q[j]),ids[i])
    M,v = A[j]-A[i],q[j]-q[i]
    H = .1*(A.T@A)/len(x)+.5*(M.T@M)/max(1,len(v))
    H.diagonal().add_(1.e-5)
    G,B = velocity_system(M,v,graph)
    H = torch.kron((H+G).contiguous(),torch.eye(z.size(1),device=x.device,dtype=x.dtype))
    ref = torch.linalg.solve(H,B.flatten()).view_as(B)
    torch.testing.assert_close(ref@inv,frozen['coef'].to(x))
    y,J = decode_frame(expert.decoder,expert.encoder.shared,z)
    old = y-x
    R,g = inverse_system(A,(J@inv.T)*unit,old*unit)
    # Reserve 10% of the quadratic term for curvature of the frozen decoder.
    problem = Budget(H,B,1.1*R,g)

    def code(C):
        return z+factor*(F@(C@inv))

    def replay(C):
        pred = net.autoencoder.decode(expert.decoder(code(C)))
        return inspect(x,old,pred-x,unit,C)

    def record(tag,result,mu,step):
        if tag!='budget' and not result.valid():
            raise ArithmeticError('Unprotected training update.')
        C,r = result.coef,result.residual
        drift = (A@C).norm()
        denom = (A@ref).norm().clamp_min(1.e-16)
        scale = unit/math.sqrt(len(x))
        log = dict(expert=k,tag=tag,points=len(x),multiplier=mu,cuts=len(problem.h),
                   step=step,relative=float(drift/denom),rms=float(old.norm()*scale),
                   updated=float(r.norm()*scale),drift=float((r-old).norm()*scale),
                   variation=speed(v,graph),updated_variation=speed(v+M@C,graph),
                   point_lost=len(result.points),**result.stats)
        return tag,dict(c=c.cpu(),w=w.cpu(),coef=(C@inv).cpu()),log

    C,mu = problem.solve()
    trial = replay(C)
    yield record('budget',trial,mu,1.)
    final,step = shorten(trial,replay,x,old,unit)
    yield record('ray',final,mu,step)
    for _ in range(4):
        if not len(trial.points) and not len(trial.pairs):
            break
        _,J = decode_frame(expert.decoder,expert.encoder.shared,code(trial.coef))
        problem.add(*planes(A,J@inv.T,x,trial.residual,old,trial.coef,
                            trial.points,trial.pairs,unit))
        C,mu = problem.solve()
        trial = replay(C)
    final,step = shorten(trial,replay,x,old,unit)
    yield record('project',final,mu,step)


@torch.no_grad()
def train(cfg):
    if not cfg.train or cfg.sample:
        raise ValueError('Expected training trajectories.')
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    raw,_,x,scale,_,ds = inputs(cfg)
    base = build(raw,x,cfg.fit)['base'].double()
    (_,v), = tracks(cfg,x,ds)
    pts,edges,_ = pack([a.double() for a in v])
    consecutive = torch.zeros(len(pts),device=pts.device,dtype=torch.bool)
    consecutive[edges] = True
    ids = torch.arange(len(pts),device=pts.device)
    ids[1:] += (~consecutive[:-1]).long().cumsum(0)
    support = margins(base,encode(base,pts))>0
    saved = torch.load(OUT/cfg.original/'separation.pth',map_location='cpu',weights_only=True)
    original = saved['layers']['inner']
    if saved['signature']!=signature(base,x) or set(original)!=set(range(support.size(1))):
        raise ValueError('Changed input or missing reference fit.')
    layers,log = {t:{} for t in TAGS},[]
    for k,take in enumerate(support.T):
        for tag,state,r in fit_chart(base,k,pts[take],ids[take],scale/math.sqrt(x.size(1)),original[k]):
            layers[tag][k] = state
            log.append(r)
            print(k,tag,r['cuts'],round(r['relative'],6),r['point_lost'],r['lost'],
                  r['rescued'],round(r['updated']-r['rms'],7),flush=True)
    torch.save(dict(layers=layers,signature=signature(base,x),interior=TAGS),folder/'separation.pth')
    table(folder/'fit.csv',log)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original',required=True,help='Training-only interior basis and inner fit.')
    train(options(p))
