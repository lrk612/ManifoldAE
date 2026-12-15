"""Finite-grid handoff diagnostics for one trajectory. Interpolants are not observations."""
import math

import torch


def _point(x,i,t,policy):
    """Chord or unit-step Catmull-Rom segment. End velocities are one-sided."""
    a,b = x[i],x[i+1]
    t = t[...,None]
    line = (1-t)*a+t*b
    if policy=='line':
        return line
    d = b-a
    u = torch.where((i==0)[...,None],d,(b-x[(i-1).clamp_min(0)])*.5)
    v = torch.where((i+2==len(x))[...,None],d,(x[(i+2).clamp_max(len(x)-1)]-a)*.5)
    return line+t*(1-t)*((1-t)*(u-d)-t*(v-d))


def _rms(x):
    return x.square().mean(-1).sqrt()


def _bounds(t,grid,good,test):
    # Find the connected sampled component containing the tie. Refine each
    # side to the first failed probe. Width is a fraction of one frame step.
    bad = ~good
    left = torch.where(bad&(grid<t[:,None]),grid,-1.).amax(1)
    right = torch.where(bad&(grid>t[:,None]),grid,2.).amin(1)
    outside = torch.stack((left,right),1)
    clipped = (outside<0)|(outside>1)
    outside = outside.clamp(0.,1.)
    inside = t[:,None].expand_as(outside)
    for _ in range(16):
        mid = (inside+outside)*.5
        ok = test(mid)
        clipped &= ok
        inside = torch.where(ok,mid,inside)
        outside = torch.where(ok,outside,mid)
    return torch.where(clipped,outside.round(),inside)


def _scan(x,idx,policy,evaluate,grid,factor,owner):
    points = _point(x,idx[:,None],grid,policy)
    s,_,err = evaluate(points.flatten(0,1))
    s,err = [v.unflatten(0,points.shape[:2]) for v in (s,err)]
    top = s.argmax(-1)
    if not (torch.equal(top[:,0],owner[idx]) and torch.equal(top[:,-1],owner[idx+1])):
        raise ValueError('Batched prediction changed a frame owner')
    e,j = torch.where(top[:,:-1]!=top[:,1:])
    pair = torch.stack((top[e,j],top[e,j+1]),1)
    row = torch.arange(len(pair),device=x.device)
    intervals = idx[e]
    lo,hi = grid[j],grid[j+1]
    hidden = torch.zeros_like(e,dtype=torch.bool)
    # Refine every observed change, including returns and intervening experts.
    for _ in range(38):
        mid = (lo+hi)*.5
        scores,_,_ = evaluate(_point(x,intervals,mid,policy))
        a,b = scores.gather(1,pair).unbind(1)
        hidden |= scores.amax(1)>torch.maximum(a,b)
        lo,hi = torch.where(a>b,mid,lo),torch.where(a>b,hi,mid)
    t = (lo+hi)*.5
    root = _point(x,intervals,t,policy)
    scores,y,errors = evaluate(root)
    eq = scores.gather(1,pair)
    tol = 1.e-8 if scores.dtype==torch.float64 else 1.e-5
    hidden |= scores.amax(1)>eq.amax(1)+tol
    visible = ~hidden&((eq[:,0]-eq[:,1]).abs()<=tol)
    side = errors.gather(1,pair).amax(1)
    gap = _rms(y[row,pair[:,0]]-y[row,pair[:,1]])*factor

    def good(scores,errors):
        return (scores.amax(-1,keepdim=True)-scores<.5)&(errors<=.05)

    def test(times):
        p = _point(x,intervals[:,None],times,policy)
        z,_,r = evaluate(p.flatten(0,1))
        return good(z,r).gather(1,pair.repeat_interleave(2,0)).all(1).reshape_as(times)

    mask = good(s,err)[e].gather(2,pair[:,None].expand(-1,len(grid),-1)).all(2)
    bounds = _bounds(t,grid,mask,test)
    width = torch.where(side<=.05,bounds[:,1]-bounds[:,0],0.)
    first,last = top[:,0],top[:,-1]
    third = ((top!=first[:,None])&(top!=last[:,None])).any(1)
    direct = visible&(pair[:,0]==first[e])&(pair[:,1]==last[e])
    for k in range(len(idx)):
        found = (e==k)&visible
        valid = int(found.sum())
        changes = int((e==k).sum())
        yield dict(policy=policy,changes=changes,unresolved=changes-valid,
                   third=int(third[k]|hidden[e==k].any()),false_handoff=int(not direct[e==k].any()),
                   tie_fail=int((side[found]>.05).any()),
                   tie_error=float(side[found].max()) if valid else None,
                   tie_gap=float(gap[found].max()) if valid else None,
                   width=float(width[found].min()) if valid else None,
                   tie_t=float(t[e==k][0]) if changes==valid==1 else None)


@torch.no_grad()
def inspect(x,predict,factor,residual):
    """Return summaries and one row per original switch per interpolation policy.

    Endpoint errors include discarded field energy. Between frames only the
    projected errors are known. A small tie_error cannot certify a true seam.
    """
    residual = torch.as_tensor(residual,device=x.device,dtype=x.dtype)
    if (x.ndim!=2 or x.size(1)!=64 or not len(x) or not x.is_floating_point()
            or residual.shape!=(len(x),) or (residual<0).any() or not math.isfinite(factor)
            or factor<=0 or not torch.isfinite(x).all() or not torch.isfinite(residual).all()):
        raise ValueError('Expected a finite trajectory, positive scale and nonnegative residuals')

    def evaluate(p):
        pairs = [predict(z) for z in p.split(1024)]
        s,y = map(torch.cat,zip(*pairs))
        if (s.ndim!=2 or s.size(0)!=len(p) or s.size(1)<1 or y.shape!=(*s.shape,64)
                or not torch.isfinite(s).all() or not torch.isfinite(y).all()):
            raise ValueError('Invalid scores or predictions')
        return s,y,_rms(y-p[:,None])*factor

    s,y,err = evaluate(x)
    err = torch.hypot(err,residual[:,None])
    owner = s.argmax(1)
    idx = torch.where(owner[:-1]!=owner[1:])[0]
    grid = torch.linspace(0.,1.,33,device=x.device,dtype=x.dtype)
    edges = []
    for batch in idx.split(64) if len(idx) else ():
        ids = torch.stack((batch,batch+1),1)
        pair = owner[ids]
        sel = pair[:,None].expand(-1,2,-1)
        endpoint = err[ids].gather(2,sel)
        gap = _rms(y[ids,pair[:,0,None]]-y[ids,pair[:,1,None]]).amax(1)*factor
        inside = s[ids].amax(2,keepdim=True)-s[ids].gather(2,sel)<.5
        chord = _point(x,batch[:,None],grid,'line')
        cubic = _point(x,batch[:,None],grid,'hermite')
        delta = _rms(chord-cubic).amax(1)*factor
        for policy in ('line','hermite'):
            for k,row in enumerate(_scan(x,batch,policy,evaluate,grid,factor,owner)):
                edges.append(dict(index=int(batch[k]),left=int(pair[k,0]),right=int(pair[k,1]),
                                  endpoint_error=float(endpoint[k].max()),
                                  endpoint_gap=float(gap[k]),
                                  endpoint_ok=int((endpoint[k]<=.05).all()),
                                  endpoint_in_band=int(inside[k].all()),
                                  fail_in_band=int(((endpoint[k]>.05)&inside[k]).any()),
                                  owner_fail=int((endpoint[k].diagonal()>.05).any()),
                                  arc_delta=float(delta[k]),**row))

    line = [r for r in edges if r['policy']=='line']
    summary = dict(frames=len(x),switches=len(idx),both_ok=sum(r['endpoint_ok'] for r in line),
                   owner_fail=sum(r['owner_fail'] for r in line),
                   arc_delta_max=max((r['arc_delta'] for r in line),default=None))
    for policy in ('line','hermite'):
        rows = [r for r in edges if r['policy']==policy]
        for key in ('changes','unresolved','third','false_handoff','tie_fail'):
            summary[policy+'_'+key] = sum(r[key] for r in rows)
        for key in ('tie_error','tie_gap','width'):
            fn = min if key=='width' else max
            summary[policy+'_'+key+('_min' if fn==min else '_max')] = fn(
                (r[key] for r in rows if r[key] is not None),default=None)
    return summary,edges
