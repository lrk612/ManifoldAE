"""Diagnose loss of separation in a chart independently of latent units."""
import math

import torch

from chart_boundary import segments,locate
from chart_step import decode_frame
from connected_fit import inputs
from pilot import OUT
from report import table
from scale_eval import options,tests
from scale_fit import build
from spatial_fit import margins
from verify import encode


def normalize(x,z):
    """Scale code distances by training covariance and local observation radius."""
    n,d = z.shape
    center = z.mean(0)
    _,s,V = torch.linalg.svd(z-center,full_matrices=False)
    if n<=d or s[-1]<=s[0]*max(n,d)*torch.finfo(z.dtype).eps:
        raise ValueError('No full-rank training frame.')
    transform = (V.T/s)*((x-x.mean(0)).norm()/math.sqrt(d))
    return center,transform


def count(p,z,y,frame,block=256):
    """Enumerate unordered held-out pairs once under each chart."""
    origin,W = frame
    code = (z-origin)@W
    residual = y-p
    totals = p.new_zeros(6,dtype=torch.long)
    low = p.new_full((2,),float('inf'))
    for a in range(0,len(p),block):
        def dist(t):
            return torch.cdist(t[a:a+block],t[a:],compute_mode='donot_use_mm_for_euclid_dist')
        length = dist(p)
        keep = torch.triu(length>1.e-12,diagonal=1)
        bad = keep&(dist(residual)>=length)
        slope = dist(code)/length.clamp_min(1.e-12)
        low = torch.minimum(low,torch.stack([slope.masked_fill(~mask,torch.inf).amin()
                                            for mask in (keep,bad)]))
        small = keep&(slope<.1)
        totals += torch.stack([m.sum() for m in
                              (keep,bad,small,small&bad,keep&(slope<=1.e-10),bad&(slope<.01))])
    pairs,failed,low_all,low_bad,flat,severe = totals.tolist()
    return dict(pairs=pairs,bad=failed,small=low_all,bad_small=low_bad,flat=flat,severe=severe,
                minimum=float(low[0]) if pairs else None,minimum_bad=float(low[1]) if failed else None)


def positions(net,path):
    def scores(v):
        return net.moe.gate(encode(net,v))
    owner = torch.cat([scores(t).argmax(1) for t in path.flatten(0,1).split(512)])
    owner = owner.view(path.shape[:2])
    a,b = torch.where(owner[:,:-1]!=owner[:,1:])
    pair = torch.stack((owner[a,b],owner[a,b+1]),1)
    if not len(pair):
        empty = path.new_empty(0,path.size(2))
        return empty,empty,pair
    x,v,ok,_ = locate(scores,segments(path,a,b),pair,'hermite')
    return x[ok],v[ok],pair[ok]


def direction(net,x,v,i,j,unit):
    """Projection and an oracle coordinate step. Only the two requested charts count."""
    e = net.moe.experts[i]
    z = e.encoder(encode(net,x))
    y,B = decode_frame(e.decoder,e.encoder.shared,z)
    Q,R = torch.linalg.qr(B,mode='reduced')
    if (R.diagonal(dim1=1,dim2=2).abs()<1.e-12).any():
        raise ValueError('Degenerate decoder frame.')
    pair = torch.stack([torch.full_like(j,i),j],1)
    def gap(p):
        a,b = net.moe.gate(encode(net,p)).gather(1,pair).unbind(1)
        return a-b
    def good(p):
        domain = margins(net,encode(net,p)).gather(1,pair).amin(1)>0
        return domain&((x-p).norm(dim=1)*unit<=.05)
    def jac(p):
        with torch.enable_grad():
            u = p.detach().requires_grad_(True)
            return torch.autograd.grad(gap(u).sum(),u)[0]
    before = good(y)
    g = jac(y)
    projected = torch.einsum('bDd,bD->bd',Q,g)
    squared = projected.square().sum(1)
    leverage = squared.sqrt()/g.norm(dim=1).clamp_min(1.e-12)
    # Change a single score difference to first order, then test the exact decoder.
    rhs = (gap(x)-gap(y))[:,None]*projected/squared.clamp_min(1.e-20)[:,None]
    dz = torch.linalg.solve_triangular(R,rhs[:,:,None],upper=True).squeeze(2)
    moved = net.autoencoder.decode(e.decoder(z+dz))
    after = good(moved)
    speed = (jac(x)*v).sum(1).abs()
    return before,after,leverage,rhs.norm(dim=1)*unit,speed/unit


def handoff(net,path,unit):
    x,v,pair = positions(net,path)
    if not len(pair):
        empty = {a+'_'+b:None for a in ('pass','fail') for b in ('leverage','length','slope')}
        return dict(n=0,fail=0,rescued=0,lost=0,weak=0,**empty)
    raw = []
    for i in pair.unique().tolist():
        r,c = torch.where(pair==i)
        raw.append(direction(net,x[r],v[r],i,pair[r,1-c],unit))
    ok,after,q,step,speed = (torch.cat(b) for b in zip(*raw))
    if not torch.isfinite(torch.stack([q,step,speed])).all():
        raise ValueError('Nonfinite gate derivative.')
    result = dict(n=len(ok),fail=int((~ok).sum()),rescued=int((~ok&after).sum()),
                  lost=int((ok&~after).sum()),weak=int((~ok&(q<.1)).sum()))
    for name,val in [('leverage',q),('length',step),('slope',speed)]:
        for prefix,keep in [('fail',~ok),('pass',ok)]:
            result[prefix+'_'+name] = float(val[keep].median()) if keep.any() else None
    return result


def profile(net,train,pts):
    p = torch.cat((train,pts))
    h = torch.cat([encode(net,t) for t in p.split(512)])
    mask = margins(net,h)>0
    for k,e in enumerate(net.moe.experts):
        idx = mask[:,k]
        cut = int(idx[:len(train)].sum())
        X = p[idx]
        a = h[idx]
        z = e.encoder(a)
        y = net.autoencoder.decode(e.decoder(z[cut:]))
        frame = normalize(X[:cut],z[:cut])
        yield dict(expert=k,train=cut,test=len(y),**count(X[cut:],z[cut:],y,frame))


@torch.no_grad()
def run(cfg):
    net,_,train,scale,_,ds = inputs(cfg)
    base = build(net,train,cfg.fit)['base'].double()
    unit = scale/train.size(1)**.5
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    batches,events = [],[]
    for split,tracks in tests(cfg,ds):
        track = tracks.double()
        stats = list(profile(base,train.double(),track.flatten(0,1)))
        result = handoff(base,track,unit)
        print(split,sum(r['bad'] for r in stats),result,flush=True)
        batches.extend(dict(split=split,**r) for r in stats)
        events.append(dict(split=split,**result))
    table(dest/'codes.csv',batches)
    table(dest/'tangent.csv',events)


if __name__=='__main__':
    run(options())
