"""Mine transverse intersections from time-ordered observations, without secant triggers."""
import argparse
import math

import torch

from chart_boundary import segments,interpolate
from connected_fit import inputs
from crossing_probe import refine,solve
from latent_probe import normalize
from pilot import OUT
from report import table
from scale_data import training
from scale_eval import tests
from scale_fit import build,identity
from spatial_fit import margins
from step_eval import arguments
from verify import encode


def pack(tracks):
    """Never join unrelated runs. Left vertex IDs refer to the original frames."""
    points,ids,blocks = [],[],[]
    offset = 0
    for v in tracks:
        n,m,d = v.shape
        if not n or m<2 or not torch.isfinite(v).all():
            raise ValueError('Need finite, nonempty trajectories with two or more frames.')
        i = torch.arange(n*m,device=v.device)
        i = i[i%m<m-1]
        blocks.append(segments(v,i//m,i%m))
        points.append(v.flatten(0,1))
        ids.append(i+offset)
        offset += n*m
    return torch.cat(points),torch.cat(ids),tuple(map(torch.cat,zip(*blocks)))


def candidates(ids,z,block=256):
    """Screen bounding boxes, then intersect chords and recover full time fractions."""
    n,m,d = z.shape
    if n!=len(ids) or m<2 or d!=2 or not torch.isfinite(z).all():
        raise ValueError('Expected a planar polyline per segment.')
    lo,hi = z.amin(1),z.amax(1)
    x,y = lo.unbind(1)
    X,Y = hi.unbind(1)
    pairs,times = [],[]
    for start in range(0,n,block):
        a = slice(start,start+block)
        hit = (X[a,None]>=x)&(x[a,None]<=X)&(Y[a,None]>=y)&(y[a,None]<=Y)
        left,right = torch.where(torch.triu(hit,diagonal=start+1))
        left = left+start
        ok = (ids[right]-ids[left]).abs()>1
        left,right = left[ok],right[ok]
        for ii,jj in zip(left.split(32768),right.split(32768)):
            if not len(ii):
                continue
            # Test all pairs of subchords in the overlapping boxes.
            i,j = torch.meshgrid(*[torch.arange(m-1,device=z.device)]*2,indexing='ij')
            a,b = ii[:,None],jj[:,None]
            i,j = i.flatten(),j.flatten()
            u,v = z[a,i],z[b,j]
            t,ok = solve((z[a,i+1]-u).flatten(0,1),(z[b,j+1]-v).flatten(0,1),
                         (v-u).flatten(0,1))
            keep = ok&(t>=0).all(1)&(t<=1).all(1)
            r,c = torch.where(keep.reshape(len(ii),-1))
            pairs.append(torch.stack([ii[r],jj[r]],1))
            times.append((t[keep]+torch.stack([i[c],j[c]],1))/(m-1))
    if not pairs:
        return ids.new_empty((0,2)),z.new_empty((0,2))
    return torch.cat(pairs),torch.cat(times)


def distinct(pair,t):
    """Collapse duplicate Newton starts for a root, retaining distinct roots on one pair."""
    if not len(pair):
        return pair.new_empty(0)
    key = torch.cat([pair,torch.round(t*1.e7).long()],1)
    _,inv = torch.unique(key,dim=0,return_inverse=True)
    idx = torch.arange(len(pair),device=pair.device)
    return idx.new_full((len(idx),),len(idx)).scatter_reduce_(0,inv,idx,'amin').sort().values[:int(inv.max())+1]


def knots(data,parts):
    return torch.stack([interpolate(data,i/parts,'hermite')[0] for i in range(parts+1)],1)


def roots(code,data,pair,t,unit):
    """Refine using the actual encoder and the cubic in observation space."""
    matches,steps = [],[]
    for ij,start in zip(pair.split(1024),t.split(1024)):
        if not len(ij):
            continue
        p,s,ok,_ = refine(code,tuple(v[ij.flatten()] for v in data),start,'hermite',iterations=6)
        ok &= (p[::2]-p[1::2]).norm(dim=1)*unit>1.e-5
        matches.append(ij[ok])
        steps.append(s[ok])
    if not matches:
        return pair,t
    ij,t = torch.cat(matches),torch.cat(steps)
    keep = distinct(ij,t)
    return ij[keep],t[keep]


def positions(data,pair,t):
    return interpolate(tuple(v[pair.flatten()] for v in data),t.reshape(-1,1),'hermite')[0]


def collect(net,x,packed,unit,parts,buffer):
    points,ids,data = packed
    all_knots = knots(data,parts).flatten(0,1)
    h = torch.cat([encode(net,p) for p in all_knots.split(2048)])
    coarse = margins(net,h).unflatten(0,(-1,parts+1)).amax(1)>-buffer
    fit = encode(net,x)
    support = margins(net,fit)>0
    records,cache = [],[]
    for k,expert in enumerate(net.moe.experts):
        subset = torch.where(coarse[:,k])[0]
        take = support[:,k]
        mean,W = normalize(x[take],expert.encoder(fit[take]))
        def plane(f):
            return ((expert.encoder(f)-mean)@W)*unit
        def code(u):
            return plane(encode(net,u))
        if len(subset)>1:
            v = h.unflatten(0,(-1,parts+1))[subset].flatten(0,1)
            z = torch.cat([plane(u) for u in v.split(2048)]).unflatten(0,(-1,parts+1))
            ab,st = candidates(ids[subset],z)
            pair,t = roots(code,data,subset[ab],st,unit)
        else:
            ab = pair = ids.new_empty((0,2))
            t = points.new_empty((0,2))
        p = positions(data,pair,t)
        m = margins(net,encode(net,p))[:,k].reshape(-1,2) if len(p) else t
        valid = (m>0).all(1)
        top = (m==.5).all(1)
        record = dict(expert=k,edges=len(ids),eligible=len(subset),starts=len(ab),
                      roots=len(pair),inside=int(valid.sum()),owned=int(top.sum()))
        records.append(record)
        cache.append((pair.cpu(),t.cpu()))
        print('chart',k,*list(record.values())[1:],flush=True)
    return cache,records


def tracks(cfg,x,ds):
    if cfg.train:
        yield 'train',[v.to(x) for v in training(cfg,x,tracks_only=True)]
        return
    for split,v in tests(cfg,ds):
        yield split,[v]


@torch.no_grad()
def run(cfg):
    if cfg.parts<1 or cfg.buffer<0 or not math.isfinite(cfg.buffer):
        raise ValueError('Invalid screening parameters.')
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    net,_,x,scale,_,ds = inputs(cfg)
    base = build(net,x,cfg.fit)['base'].double()
    unit = scale/math.sqrt(x.size(1))
    summary = []
    for name,v in tracks(cfg,x,ds):
        packed = pack([u.double() for u in v])
        cache,records = collect(base,x.double(),packed,unit,cfg.parts,cfg.buffer)
        data = dict(cache=cache,digest=identity(base,packed[0]),counts=[list(q.shape) for q in v],
                    parts=cfg.parts,buffer=cfg.buffer,split=name)
        torch.save(data,dest/f'{name}.pth')
        summary.extend(dict(split=name,**r) for r in records)
    table(dest/'search.csv',summary)


def options(parser=None):
    p = parser or argparse.ArgumentParser(description=__doc__)
    p.add_argument('fit')
    p.add_argument('--train',action='store_true')
    p.add_argument('--fresh',action='store_true')
    p.add_argument('--parts',type=int,default=2)
    p.add_argument('--buffer',type=float,default=.5)
    return arguments(parser=p)


if __name__=='__main__':
    run(options())
