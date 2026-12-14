"""Observed separating planes for short pairs of trajectory segments."""
import torch
from torch.nn.functional import normalize

from arc_search import knots
from corridor_audit import track_ids
from spatial_fit import margins
from verify import encode


def dot(u,v):
    return (u*v).sum(-1)


def nearest(edges):
    """Minimize distance on the two segments. Check the interior and all four sides."""
    if edges.ndim!=4 or edges.shape[1:3]!=(2,2) or not edges.is_floating_point():
        raise ValueError('Require two line segments per pair.')
    a,b = edges[:,0].unbind(1)
    c,d = edges[:,1].unbind(1)
    u,v,r = b-a,d-c,c-a
    uu,vv,uv = dot(u,u),dot(v,v),dot(u,v)
    ur,vr = dot(u,r),dot(v,r)
    def divide(x,y):
        return torch.where(y>0,x/y.clamp_min(torch.finfo(x.dtype).tiny),0.)
    det = uu*vv-uv.square()
    s,t = divide(vv*ur-uv*vr,det),divide(uv*ur-uu*vr,det)
    z = torch.zeros_like(s)
    i = torch.stack([z,z+1,divide(ur,uu),divide(ur+uv,uu),s],1).clamp(0.,1.)
    j = torch.stack([divide(-vr,vv),divide(uv-vr,vv),z,z+1,t],1).clamp(0.,1.)
    diff = r[:,None]+v[:,None]*j[:,:,None]-u[:,None]*i[:,:,None]
    idx = diff.square().sum(2).argmin(1,keepdim=True)
    return torch.cat([p.gather(1,idx) for p in (i,j)],1)


def axis(edges):
    t = nearest(edges)
    a,b = edges.unbind(2)
    x,y = (a+t[...,None]*(b-a)).unbind(1)
    return normalize(y-x,dim=1), (y-x).norm(dim=1)


def gap(samples,n):
    """Positive iff the two sampled hulls are strictly ordered in the given direction."""
    if samples.ndim!=4 or samples.size(1)!=2 or n.shape!=(len(samples),samples.size(3)):
        raise ValueError('Incompatible segment samples and directions.')
    a,b = dot(samples,n[:,None,None]).unbind(1)
    return b.amin(1)-a.amax(1)


def neighbors(x,track,width=16,block=256):
    """Union of directed nearest neighbors from other tracks, in observation space."""
    if x.ndim!=2 or track.shape!=(len(x),) or not 0<width<len(x) or block<1:
        raise ValueError('Invalid search.')
    pairs = []
    for i in range(0,len(x),block):
        s = slice(i,i+block)
        d = torch.cdist(x[s],x,compute_mode='donot_use_mm_for_euclid_dist')
        d[track[s,None]==track] = torch.inf
        value,j = d.topk(width,largest=False)
        a,b = torch.where(value.isfinite())
        p,q = i+a,j[a,b]
        pairs.append(p.minimum(q)*len(x)+p.maximum(q))
    code = torch.cat(pairs).unique(sorted=True)
    return torch.stack([code//len(x),code%len(x)],1)


def geometry(samples,pair,unit):
    """Use endpoint chords to choose the plane and recheck on the cubic midpoint."""
    rows = []
    for a in pair.split(4096):
        v = samples[a]
        n,_ = axis(v[:,:,[0,-1]])
        dist = gap(v,n)
        ok = dist*unit>1.e-5
        rows.append((a[ok],n[ok],dist[ok]))
    return tuple(map(torch.cat,zip(*rows)))


@torch.no_grad()
def observe(packed,runs,unit):
    _,left,data = packed
    samples = knots(data,2)
    track = track_ids(runs)[left]
    pair = neighbors(samples[:,1],track)
    p,n,d = geometry(samples,pair,unit)
    print('cross-track, separated',len(pair),len(p),flush=True)
    return samples,p,n,d


@torch.no_grad()
def candidates(net,observed):
    samples,pair,n,d = observed
    h = torch.cat([encode(net,x) for x in samples.flatten(0,1).split(2048)])
    member = margins(net,h).unflatten(0,(-1,3)).amin(1)>0
    i,k = torch.where(member[pair[:,0]]&member[pair[:,1]])
    if not len(i):
        raise ValueError('No shared chart for observed pairs.')
    return pair[i],k,n[i],d[i],h.unflatten(0,(-1,3))
