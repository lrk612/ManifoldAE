"""Training windows around original crossings, one vote per chart and edge pair.

Only the observed Hermite arcs have a continuous separation check. Chart support
is sampled and winding concerns the polygons connecting the encoded samples.
"""
import argparse
import math

import torch

from arc_search import knots,positions,tracks
from edge_degree import measure
from edge_eval import config,setup
from latent_probe import normalize
from receiver_sites import archive
from report import table
from spatial_fit import margins
from verify import encode


def windows(ids,pair,span):
    """Extend both center edges without crossing a track break or sharing a frame."""
    if span not in (1,3):
        raise ValueError('Expected one or three time edges.')
    offset = torch.arange(-(span//2),span//2+1,device=ids.device)
    idx = pair[:,:,None]+offset
    center = ids[pair]
    ok = (center[:,0]-center[:,1]).abs()>span
    ok &= ((idx>=0)&(idx<len(ids))).all((1,2))
    ok &= (ids[idx.clamp(0,len(ids)-1)]==center[:,:,None]+offset).all((1,2))
    return ok,idx[ok]


def separated(data,root,unit):
    """A positive projected gap separates both unions of Bezier control hulls."""
    x,y,u,v = data
    hull = torch.stack([x,x+u/3.,y-v/3.,y],3).flatten(2,3)
    a,b = hull.unbind(1)
    delta = root[:,0]-root[:,1]
    def gap(axis):
        normal = axis/axis.norm(dim=1,keepdim=True).clamp_min(1.e-15)
        return ((a*normal[:,None]).sum(2).amin(1)-(b*normal[:,None]).sum(2).amax(1))*unit
    good = gap(delta)>1.e-5
    # Remove both mean tangent components. Each candidate must pass the full
    # control-point test, even for collinear or degenerate mean tangents.
    for tangent in (y[:,:,-1]-x[:,:,0],(y-x)[:,:,x.size(2)//2]):
        i,j = tangent.unbind(1)
        def remove(d,t):
            return d-((d*t).sum(1)/t.square().sum(1).clamp_min(1.e-30))[:,None]*t
        axis = remove(remove(delta,i),remove(j,i))
        good |= gap(axis)>1.e-5
    return good


def counts(z,ref):
    """Use the same valid set for both nonzero counts. Invalid is never a loss."""
    a,b = measure(ref),measure(z,ref)
    valid = a['valid']&b['valid']
    old,new = a['degree']!=0,b['degree']!=0
    def n(mask):
        return int(mask.sum())
    return dict(valid=n(valid),invalid=n(~valid),base_invalid=n(~a['valid']),
                new_invalid=n(~b['valid']),before_invalid=n(a['valid']&old&~b['valid']),
                before=n(valid&old),after=n(valid&new),stable=n(b['stable']&old),
                kept=n(valid&old&new),lost=n(valid&old&~new),added=n(valid&~old&new))


def blocks(f,p):
    return torch.cat([f(v) for v in p.split(512)])


def chart(bank,k,packed,pair,t,unit,h,mask):
    pts,ids,data = packed
    base = bank['base']
    def features(p):
        return blocks(lambda u:encode(base,u),p)
    def support(q):
        return blocks(lambda u:margins(base,u)[:,k]>0,q)
    def codes(net,q):
        return blocks(net.moe.experts[k].encoder,q)
    root = pts.new_empty(0,2,pts.size(1))
    if len(pair):
        p = positions(data,pair,t)
        active = support(features(p)).view(-1,2).all(1)
        pair,root = pair[active],p.view(-1,2,pts.size(1))[active]
    total = len(pair)
    if total:
        # Multiple roots of one pair share both polylines. Use the first active
        # root only to propose a direction for the observation-space check.
        pair,inv = torch.unique(pair,dim=0,return_inverse=True)
        first = inv.new_full((len(pair),),total)
        first.scatter_reduce_(0,inv,torch.arange(total,device=inv.device),'amin')
        root = root[first]
        mean,W = normalize(pts[mask],codes(base,h[mask]))
        W = W*unit
    for span in (1,3):
        allowed,idx = windows(ids,pair,span)
        n,m = len(idx),8*span+1
        supported = distinct = 0
        if n:
            values = tuple(x[idx] for x in data)
            samples = knots(tuple(x.flatten(0,2) for x in values),8)
            samples = torch.cat([samples[:,:8].reshape(n,2,m-1,-1),values[1][:,:,-1:]],2)
            q = features(samples.flatten(0,2))
            inside = support(q).view(n,2*m).all(1)
            keep = inside&separated(values,root[allowed],unit)
            supported,distinct = int(inside.sum()),int(keep.sum())
            q = q.view(n,2*m,-1)[keep].flatten(0,1)
        for tag,net in bank.items():
            z = pts.new_empty(0,2,m,2)
            if distinct:
                z = ((codes(net,q)-mean)@W).view(distinct,2,m,2)
            if tag=='base':
                ref = z
            yield dict(expert=k,tag=tag,span=span,roots=total,n=len(pair),available=n,
                       support=supported,separated=distinct,**counts(z,ref))


@torch.no_grad()
def run(cfg):
    if not cfg.train or cfg.sample:
        raise ValueError('Training crossing windows only.')
    folder,bank,x,scale,_,ds = setup(cfg)
    base = bank['base']
    (_,v), = tracks(cfg,x,ds)
    packed,cache = archive(base,v,cfg.search,'train')
    h = blocks(lambda q:encode(base,q),packed[0])
    supported = blocks(lambda q:margins(base,q)>0,h)
    unit = scale/math.sqrt(x.size(1))
    rows = [r for k,(pair,t) in enumerate(cache)
            for r in chart(bank,k,packed,pair,t,unit,h,supported[:,k])]
    table(folder/'windows.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--search',required=True)
    run(config(p))
