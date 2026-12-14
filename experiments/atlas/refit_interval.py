"""Post-hoc feasibility of a constant decoder residual scale per expert, never used for training."""
import math

import torch

from chart_boundary import branches,locate,segments
from connected_fit import inputs
from observed_fit import fit
from pilot import OUT
from readout_eval import splits
from report import table
from step_eval import arguments
from verify import encode


def limit(start,end):
    """Largest step from inside the unit ball towards its exterior, up to bisection error."""
    if (start.norm(dim=1)>=1.).any() or (end.norm(dim=1)<1.-1.e-12).any():
        raise ValueError('Unbracketed residual crossing.')
    lo = start.new_zeros((len(start),1))
    hi = torch.ones_like(lo)
    for _ in range(48):
        mid = (lo+hi)*.5
        inside = (start+mid*(end-start)).norm(dim=1,keepdim=True)<1.
        lo,hi = torch.where(inside,mid,lo),torch.where(inside,hi,mid)
    return hi.flatten()


def secants(x,raw,adjusted):
    """Only pairs with a previously passing secant and a failing end can impose a cap."""
    count = x.new_zeros(3,dtype=torch.long)
    starts,ends = [],[]
    for a in range(0,len(x),256):
        def distance(v):
            return torch.cdist(v[a:a+256],v[a:],compute_mode='donot_use_mm_for_euclid_dist')
        dx = distance(x)
        use = torch.triu(dx>1.e-12,diagonal=1)
        old = distance(raw)>=dx
        new = distance(adjusted)>=dx
        count += torch.stack((use.sum(),(old&use).sum(),(new&use).sum()))
        i,j = torch.where(use&new&~old)
        for dest,r in [(starts,raw),(ends,adjusted)]:
            dest.append((r[i+a]-r[j+a])/dx[i,j,None])
    cap,n = 1.,0
    if starts:
        bounds = limit(torch.cat(starts),torch.cat(ends))
        if len(bounds):
            cap,n = float(bounds.min()),len(bounds)
    total,old,new = count.tolist()
    return dict(pairs=total,old_bad=old,new_bad=new,added=n,cap=cap)


@torch.no_grad()
def audit(raw,adjusted,tracks,scale):
    def scores(x):
        return raw.moe.gate(encode(raw,x))
    x = tracks.flatten(0,1)
    logits = torch.cat([scores(u) for u in x.split(512)])
    masks = logits.amax(1,keepdim=True)-logits<.5
    owner = logits.argmax(1).view(tracks.shape[:2])
    i,j = torch.where(owner[:,:-1]!=owner[:,1:])
    pair = torch.stack((owner[i,j],owner[i,j+1]),1)
    pts,_,valid,_ = locate(scores,segments(tracks,i,j),pair,'hermite')
    pts,pair = pts[valid],pair[valid]
    def sides(net):
        return (branches(net,pts,pair)-pts[:,None])*scale/(.05*math.sqrt(x.shape[1]))
    a,b = sides(raw),sides(adjusted)
    old,new = (r.norm(dim=2).amax(1)>1. for r in (a,b))
    for k in range(masks.shape[1]):
        u = x[masks[:,k]]
        def residual(net):
            h = encode(net,u)
            y,z = net.moe.experts[k](h)
            return net.autoencoder.decode(y)-u,z
        r,z = residual(raw)
        s,w = residual(adjusted)
        torch.testing.assert_close(z,w,rtol=0.,atol=0.)
        stats = secants(u,r,s)
        # To keep every successful final tie, both sides of that tie have to pass.
        needed = (pair==k)&(~new[:,None])&(a.norm(dim=2)>1.)
        lower = 0.
        if needed.any():
            lower = float((1.-limit(b[needed],a[needed])).max())
        yield dict(expert=k,**stats,visible=len(pts),old_fail=int(old.sum()),new_fail=int(new.sum()),
                   repaired=int((old&~new).sum()),lost=int((new&~old).sum()),sides=int(needed.sum()),
                   need=lower,conflict=int(lower>stats['cap']+1.e-8))


if __name__=='__main__':
    cfg = arguments()
    dest = OUT/cfg.tag/'interval.csv'
    dest.parent.mkdir(exist_ok=True,parents=True)
    if dest.exists() or cfg.sample:
        raise ValueError('Need a fresh audit directory and no sampling flag.')
    net,_,x,scale,_,ds = inputs(cfg)
    models,_ = fit(cfg,net,x)
    base,refit = (models[k].double() for k in ('base','noise_cov'))
    records = []
    for split,tracks in splits(cfg,ds):
        group = list(audit(base,refit,tracks.double(),scale))
        print(split,max(r['need'] for r in group),min(r['cap'] for r in group),
              sum(r['conflict'] for r in group),flush=True)
        records.extend(dict(name=cfg.name,split=split,**r) for r in group)
    table(dest,records)
