"""Align another observed trajectory in time to isolate a transverse secant."""
import torch

from chart_boundary import interpolate
from corridor_audit import track_ids
from corridor_fit import neighbors,temporal
from learn import experts
from verify import encode


def aligned(anchor,data):
    """A clamped Gauss-Newton search on a cubic, retaining the nearest iterate."""
    a,b,u,v = data
    if anchor.ndim!=2 or any(p.shape!=anchor.shape for p in data):
        raise ValueError('Expected one cubic per query point.')
    def project(delta,d):
        return (delta*d).sum(1,keepdim=True)/d.square().sum(1,keepdim=True).clamp_min(1.e-20)
    t = project(anchor-a,b-a).clamp(0.,1.)
    best,value = a,(anchor-a).square().sum(1,keepdim=True)
    for _ in range(4):
        p,d = interpolate(data,t,'hermite')
        cost = (anchor-p).square().sum(1,keepdim=True)
        best = torch.where(cost<value,p,best)
        value = torch.minimum(cost,value)
        t = (t+project(anchor-p,d)).clamp(0.,1.)
    return best


def closest(x,edges,j):
    """Look both ways from j. Never cross a trajectory endpoint."""
    if edges.shape!=(len(x),2) or j.shape!=(len(x),):
        raise ValueError('Expected an adjacent pair and one cross-track index per point.')
    a,b = edges.unbind(1)
    velocity = .5*(x[b]-x[a])
    end = a==b
    # At endpoints the duplicated index determines which directed segment is valid.
    candidates = []
    for nxt in (a,b):
        k = nxt[j]
        dx = x[k]-x[j]
        direction = torch.sign(k-j)[:,None]
        start = torch.where(end[j,None],dx,direction*velocity[j])
        finish = torch.where(end[k,None],dx,direction*velocity[k])
        candidates.append(aligned(x,(x[j],x[k],start,finish)))
    u,v = candidates
    use = (x-u).square().sum(1)<=(x-v).square().sum(1)
    return torch.where(use[:,None],u,v)


@torch.no_grad()
def prepare(runs):
    x = torch.cat([u.flatten(0,1) for u in runs])
    adjacent = temporal(runs)
    j = neighbors(x,track_ids(runs),adjacent)['across'][:,0]
    p = closest(x.double(),adjacent,j)
    return x,x[j],p.to(x)


def common(scores,x,unit):
    if scores.ndim!=3 or scores.size(1)!=3 or x.ndim!=3 or x.shape[:2]!=scores.shape[:2]:
        raise ValueError('Expected the anchor and two comparable endpoints.')
    mask = (scores.amax(2,keepdim=True)-scores<.5).all(1)
    dist = (x[:,:1]-x[:,1:]).norm(dim=2)*unit
    if (dist[:,1]>dist[:,0]+1.e-6).any():
        raise ArithmeticError('Pairing increased separation.')
    return torch.where(mask&(dist.amin(1)>1.e-5)[:,None])


class Chords:
    """The two treatments use identical charts, anchors, batches and update counts."""
    @torch.no_grad()
    def __init__(self,net,points,unit,cfg,align):
        x = torch.stack(points,1)
        h = torch.cat([encode(net,u) for u in x.flatten(0,1).split(1024)])
        s = net.moe.gate(h).view(len(x),3,-1)
        h = h.view(len(x),3,-1)
        i,k = common(s,x,unit)
        if not len(i):
            raise ValueError('No eligible cross-track pairs.')
        side = 2 if align else 1
        self.x = x[i][:,[0,side]]
        self.h = h[i][:,[0,side]]
        self.k = k
        self.unit = unit
        rng = torch.Generator().manual_seed(991+cfg.seed)
        self.tape = torch.randint(len(i),(cfg.steps+8,cfg.batch//2),generator=rng).to(k.device)
        self.step = k.new_zeros(1)
        self.row = torch.arange(cfg.batch,device=k.device)
        dist = (x[i,:1]-x[i,1:]).norm(dim=2)*unit
        self.stats = dict(anchors=len(i.unique()),pairs=len(i),
                          frame=float(dist[:,0].median()),aligned=float(dist[:,1].median()))

    def __call__(self,net):
        ids = self.tape.index_select(0,self.step)[0]
        self.step.add_(1)
        features = experts(net.moe,self.h[ids].flatten(0,1))[0]
        key = self.k[ids,None].expand(-1,2).reshape(-1)
        x = self.x[ids]
        y = net.autoencoder.decode(features[self.row,key]).view_as(x)
        r = y-x
        dist = (x[:,0]-x[:,1]).square().sum(1)
        ratio = (r[:,0]-r[:,1]).square().sum(1)/dist
        return r.square().sum(2).mean()*self.unit**2+.05**2*ratio.mean()
