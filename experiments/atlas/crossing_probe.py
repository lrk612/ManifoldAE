"""Search for transverse chart intersections near observed residual secant failures."""
import math
from itertools import product

import torch

from chart_boundary import segments,interpolate
from connected_fit import inputs
from joined_step import build as joined
from landing_fit import pairs
from latent_probe import normalize
from pilot import OUT
from report import table
from scale_eval import options,tests
from scale_fit import build
from spatial_fit import margins
from verify import encode


def adjacent(ids,length):
    """Incident segment IDs without crossing track boundaries or using shared vertices."""
    links = torch.cat([ids+ids.new_tensor(d) for d in product((-1,0),repeat=2)])
    ok = ((links>=0)&(links%length!=length-1)).all(1)
    return torch.unique(links[ok&(links[:,0]+1<links[:,1])],dim=0)


def det(a,b):
    return a[:,0]*b[:,1]-a[:,1]*b[:,0]


def solve(a,b,c):
    """Solve a*s - b*t = c for two transverse velocity vectors."""
    d = det(a,b)
    active = d.abs()>1.e-12*a.norm(dim=1)*b.norm(dim=1)
    p = torch.stack((det(c,b),det(c,a)),1)
    return p/torch.where(active,d,torch.ones_like(d))[:,None],active


def refine(code,data,start,policy,iterations=8):
    """Newton on the nonlinear encoder of the interpolant, not the code polygon."""
    s = start
    for step in range(iterations+1):
        p,v = interpolate(data,s.reshape(-1,1),policy)
        z,tangent = torch.func.jvp(code,(p,),(v,))
        a,b = tangent[::2],tangent[1::2]
        gap = z[1::2]-z[::2]
        move,valid = solve(a,b,gap)
        if step<iterations:
            s = (s+move).clamp(0.,1.)
    angle = det(a,b).abs()/(a.norm(dim=1)*b.norm(dim=1)).clamp_min(1.e-30)
    ok = valid&(angle>1.e-4)&(gap.norm(dim=1)<1.e-9)&((s>1.e-6)&(s<1.-1.e-6)).all(1)
    return p,s,ok,gap.norm(dim=1)


def search(net,k,path,links,frame,unit):
    """Use the same union of candidate segments for every variant."""
    layer = net.moe.experts[k].encoder
    orig,W = frame
    def code(x):
        return ((layer(encode(net,x))-orig)@W)*unit
    def member(p):
        return (margins(net,encode(net,p))[:,k]>0).view(-1,2).all(1)
    n = path.size(1)
    stats = dict(starts=0,hermite=0,line=0,both=0,larger=0,spaced=0)
    example = dict(first='',second='',u='',v='',code_gap='',distance='')
    for idx in links.split(384):
        if not len(idx):
            continue
        flat = idx.flatten()
        data = segments(path,flat//n,flat%n)
        x,y = data[:2]
        z = code(x)
        d = code(y)-z
        start,take = solve(d[::2],d[1::2],z[1::2]-z[::2])
        take &= ((start>0.)&(start<1.)).all(1)
        if not take.any():
            continue
        stats['starts'] += int(take.sum())
        data = tuple(t[take.repeat_interleave(2)] for t in data)
        hits = []
        for policy in ('line','hermite'):
            p,s,good,gap = refine(code,data,start[take],policy)
            dist = (p[::2]-p[1::2]).norm(dim=1)*unit
            hit = good&member(p)&(dist>1.e-5)
            hits.append(hit)
            stats[policy] += int(hit.sum())
        shared = hits[0]&hits[1]
        stats['both'] += int(shared.sum())
        stats['larger'] += int((shared&(dist>.001)).sum())
        stats['spaced'] += int((shared&(dist>.01)).sum())
        if shared.any():
            j = dist.masked_fill(~shared,-1.).argmax()
            if float(dist[j])>float(example['distance'] or 0.):
                i1,i2 = idx[take][j].tolist()
                example = dict(first=i1,second=i2,u=float(s[j,0]),v=float(s[j,1]),
                               code_gap=float(gap[j]),distance=float(dist[j]))
    return {**stats,**example}


def probe(models,train,path,unit):
    base = models['base']
    pts = path.flatten(0,1)
    h = torch.cat([encode(base,p) for p in pts.split(512)])
    fit = torch.cat([encode(base,p) for p in train.split(512)])
    mask = margins(base,h)>0
    support = margins(base,fit)>0
    for k,e in enumerate(base.moe.experts):
        ids = torch.where(mask[:,k])[0]
        sel = support[:,k]
        frame = normalize(train[sel],e.encoder(fit[sel]))
        failures = {}
        for tag,model in models.items():
            if not len(ids):
                failures[tag] = ids.new_empty(0,2)
                continue
            y = model.autoencoder.decode(model.moe.experts[k](h[ids])[0])
            failures[tag] = ids[pairs(pts[ids],y-pts[ids],threshold=1.)]
        links = adjacent(torch.cat(list(failures.values())),path.size(1))
        key = lambda a:a[:,0]*len(pts)+a[:,1]
        old = key(failures['base'])
        for tag,model in models.items():
            bad = key(failures[tag])
            extra = int((~torch.isin(bad,old)).sum())
            record = search(model,k,path,links,frame,unit)
            yield dict(tag=tag,expert=k,bad=len(bad),added=extra,
                       repaired=len(old)+extra-len(bad),links=len(links),**record)


@torch.no_grad()
def main(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    net,_,x,scale,_,ds = inputs(cfg)
    ref = build(net,x,cfg.fit)['base']
    models = joined(cfg,ref,x)
    for m in models.values():
        m.double()
    results = []
    for split,path in tests(cfg,ds):
        group = list(probe(models,x.double(),path.double(),scale/x.size(1)**.5))
        results.extend(dict(split=split,**r) for r in group)
        for tag in models:
            print(split,tag,*[sum(r[k] for r in group if r['tag']==tag)
                              for k in ('bad','added','both','larger','spaced')],flush=True)
    table(dest/'intersections.csv',results)


if __name__=='__main__':
    main(options(spatial=True))
