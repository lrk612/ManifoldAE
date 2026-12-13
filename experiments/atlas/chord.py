"""Train-only probes between neighbouring observations in a fixed expert domain."""
import torch
from torch.nn import functional as F

from learn import experts
from verify import encode


def chords(x,near,radius2):
    """Perpendicular foot and midpoint on the same neighbour chords.

    Discard endpoint projections, duplicates and almost collinear triples.
    The last filter avoids enforcing a new direction on a thin curved arc.
    """
    j,l = torch.triu_indices(near.shape[1],near.shape[1],offset=1,device=x.device)
    left = x[near[:,j]]
    edge = x[near[:,l]]-left
    v = x[:,None]-left
    square = lambda a:a.square().sum(-1)
    t = (v*edge).sum(-1)/square(edge).clamp_min(1.e-18)
    height = square(v-t[...,None]*edge)
    good = (t>0)&(t<1)&(height>=.2**2*torch.minimum(square(v),square(v-edge)))
    good &= height>=1.e-8*radius2
    a,b = torch.where(good)
    u,e = left[a,b],edge[a,b]
    return a,b,u+t[a,b,None]*e,u+.5*e


class ChordBank:
    """Refresh the worst direction per anchor without sampling held-out data."""
    @torch.no_grad()
    def __init__(self,net,x,h,region,mode,count):
        if mode not in ('foot','midpoint'):
            raise ValueError(mode)
        radius2 = (x-x.mean(0)).square().sum(1).mean()
        records = []
        self.blocks = []
        start = 0
        for k,ids,dist in region.blocks:
            q = min(region.near.shape[1],len(ids)-1)
            if q<2:
                continue
            near = dist.topk(q,largest=False).indices
            a,b,foot,mid = chords(x[ids],near,radius2)
            if not len(a):
                continue
            # Exactly the same triples in the two arms, even at chart boundaries.
            f,m = torch.cat([encode(net,v) for v in torch.cat([foot,mid]).split(2048)]).chunk(2)
            def inside(u):
                score = net.moe.gate(u)
                return score.amax(1)-score[:,k]<.5
            keep = inside(f)&inside(m)
            if not keep.any():
                continue
            y,z = (foot,f) if mode=='foot' else (mid,m)
            a,b,y,z = a[keep],b[keep],y[keep],z[keep]
            records.append((ids[a],torch.full_like(a,k),y,z))
            self.blocks.append((k,ids,a,b,q*(q-1)//2,slice(start,start+len(a))))
            start += len(a)
        if not records:
            raise ValueError('No admissible training triples.')
        self.i,self.k,self.x,self.h = [torch.cat(group) for group in zip(*records)]
        self.length = (self.x-x[self.i]).square().sum(1)
        self.count = count
        self.active = self.worst(net,x,h)
        print(mode,'probes',len(self.i),'active',len(self.active),flush=True)

    @torch.no_grad()
    def worst(self,net,x,h):
        peak,which = [],[]
        for k,ids,a,b,width,sl in self.blocks:
            def decode(z):
                return net.autoencoder.decode(net.moe.experts[k](z)[0])
            r = decode(h[ids])-x[ids]
            s = decode(self.h[sl])-self.x[sl]
            score = (r[a]-s).square().sum(1)/self.length[sl]
            grid = x.new_full((len(ids),width),-1.)
            grid[a,b] = score
            best,col = grid.max(1)
            use = (b==col[a])
            peak.append(best[a[use]])
            which.append(torch.where(use)[0]+sl.start)
        peak = torch.cat(peak)
        return torch.cat(which)[peak.topk(min(len(peak),self.count)).indices]

    def loss(self,net,x,h):
        # A synthetic observation only gives a direction. No synthetic point loss.
        s = self.active
        ids,k = self.i[s],self.k[s]
        u = torch.cat([h[ids],self.h[s]])
        f = experts(net.moe,u)[0]
        y = net.autoencoder.decode(f[torch.arange(len(u),device=x.device),k.repeat(2)])
        a,b = y.chunk(2)
        ratio2 = ((a-x[ids])-(b-self.x[s])).square().sum(1)/self.length[s]
        return .05**2*F.relu(ratio2-.90**2).square().mean()
