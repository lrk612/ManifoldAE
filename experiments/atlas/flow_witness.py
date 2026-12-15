"""Recheck selected Lorenz intersections using the ODE only at evaluation time."""
from functools import lru_cache
import math

import numpy as np
from scipy.integrate import solve_ivp
import torch

from connected_fit import inputs
from crossing_probe import det,solve
from joined_step import build as joined
from pilot import OUT
from report import table,rows
from scale_eval import options
from scale_fit import build
from spatial_fit import margins
from verify import encode


TIMES = 20.+.01*np.arange(2000)


def rhs(_,u):
    x,y,z = u
    return np.array((10*(y-x),x*(28-z)-y,x*y-(8/3)*z))


def starts(seed,n):
    return np.random.default_rng(seed).uniform([-16,-16,12],[16,16,40],size=(n,3))


def train_stats(ds):
    raw = np.stack([integrate(a).y.T for a in starts(getattr(ds,'train_seed',20261207),26)[:16]])
    center,scale = raw.mean((0,1)),raw.std((0,1))
    np.testing.assert_allclose((raw-center)/scale,ds.trajectories,atol=1.e-6)
    return center,scale


def integrate(a):
    run = solve_ivp(rhs,(0.,TIMES[-1]),a,t_eval=TIMES,dense_output=True,method='DOP853',
                    rtol=1.e-10,atol=1.e-12)
    if not run.success or run.y.shape!=(3,len(TIMES)):
        raise ValueError('Incomplete Lorenz trajectory.')
    return run


@lru_cache(maxsize=40)
def trajectory(seed,k):
    if seed==20261207:
        raise ValueError('Use held-out initial conditions only.')
    return integrate(starts(seed,10)[k])


def segment(seed,index,local):
    run,frame = divmod(index,len(TIMES))
    if frame>=len(TIMES)-1:
        raise ValueError('A segment cannot cross the end of a trajectory.')
    dense = trajectory(seed,run)
    if local:
        # Restart only the 0.01 interval to avoid chaotic separation during warm-up.
        short = solve_ivp(rhs,(0.,.01),dense.y[:,frame],method='DOP853',
                          dense_output=True,max_step=.001,rtol=1.e-12,atol=1.e-14)
        if not short.success:
            raise ArithmeticError(short.message)
        return lambda s:short.sol(.01*s)
    return lambda s:dense.sol(TIMES[frame]+.01*s)


def evaluate(model,k,curves,initial,stats,projection,unit):
    """Evaluate the same learned chart, with the actual continuous velocity."""
    center,scale = stats
    expert = model.moe.experts[k]
    def encode_branch(x):
        return expert.encoder(encode(model,x))
    def samples(s):
        u = np.stack([c(t) for c,t in zip(curves,s)])
        flow = rhs(0.,u.T).T
        state = (u-center)/scale
        obs = torch.as_tensor(state,device=projection.device)@projection.T
        vel = torch.as_tensor(.01*flow/scale,device=projection.device)@projection.T
        return state,obs,vel
    s = initial
    for i in range(10):
        pos,x,v = samples(s)
        z,d = torch.func.jvp(encode_branch,(x,),(v,))
        gap = z[1:]-z[:1]
        delta,ok = solve(d[:1],d[1:],gap)
        if i<9:
            s = np.clip(s+delta[0].cpu().numpy(),0.,1.)
    y = model.autoencoder.decode(expert.decoder(z))
    h = encode(model,x)
    margin = margins(model,h)[:,k]
    top = model.moe.gate(h).argmax(1)
    angle = float(det(d[:1],d[1:]).abs()/d.norm(dim=1).prod().clamp_min(1.e-30))
    dist = float((x[0]-x[1]).norm())*unit
    decoded = float((y[0]-y[1]).norm())*unit
    errors = (y-x).norm(dim=1)*unit
    diff = float(gap.norm())
    valid = bool(ok[0]) and diff<1.e-10 and angle>1.e-4 and dist>1.e-5 and decoded<1.e-8
    valid = valid and bool((margin>0).all()) and bool(((s>1.e-6)&(s<1.-1.e-6)).all())
    return dict(u=s[0],v=s[1],distance=dist,code_gap=diff,decoded=decoded,
                margin_a=float(margin[0]),margin_b=float(margin[1]),angle=angle,
                owner_a=int(top[0]),owner_b=int(top[1]),error_a=float(errors[0]),
                error_b=float(errors[1]),valid=int(valid),both_top=int((top==k).all()))


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    net,_,x,scale,_,ds = inputs(cfg)
    models = joined(cfg,build(net,x,cfg.fit)['base'],x)
    for model in models.values():
        model.double()
    stats = train_stats(ds)
    pr = torch.as_tensor(ds.projection_matrix,dtype=x.dtype,device=x.device).double()
    unit = scale/math.sqrt(x.size(1))
    source = rows(OUT/'studyGK'/dest.name/'intersections.csv')
    records = []
    for r in source:
        if not int(r['both']):
            continue
        a,b = int(r['first']),int(r['second'])
        seed,k,tag = int(r['split']),int(r['expert']),r['tag']
        for local in (False,True):
            curves = [segment(seed,i,local) for i in (a,b)]
            initial = np.array([float(r['u']),float(r['v'])])
            result = evaluate(models[tag],k,curves,initial,stats,pr,unit)
            records.append(dict(split=seed,expert=k,tag=tag,first=a,second=b,
                                solver='restart' if local else 'dense',**result))
            print(seed,k,tag,local,result['distance'],result['valid'],flush=True)
    table(dest/'flow.csv',records)


if __name__=='__main__':
    run(options(spatial=True))
