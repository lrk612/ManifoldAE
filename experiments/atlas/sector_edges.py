"""Mine poorly separated, nonincident training edges inside each chart."""
import torch
from scipy.spatial import cKDTree

from cross_derivative import local
from pilot import neighbors


def signed_gap(p):
    """Signed separation of two segments in one or two dimensions."""
    a,b = p.split(2,dim=1)
    if p.size(2)==1:
        axes = torch.ones_like(a[:,:1])
    else:
        # The nearest feature is endpoint-endpoint or endpoint-edge.
        # Edge normals retain a negative margin when the segments cross.
        v = p[:,1::2]-p[:,::2]
        normals = torch.stack((-v[...,1],v[...,0]),2)
        rays = (a[:,:,None]-b[:,None,:]).flatten(1,2)
        axes = torch.cat((normals,rays),1)
    length = axes.norm(dim=2,keepdim=True)
    proj = (axes/length.clamp_min(1.e-8))@p.transpose(1,2)
    u,v = proj.split(2,dim=2)
    left = u.amin(2)-v.amax(2)
    right = v.amin(2)-u.amax(2)
    # A zero direction must never replace a negative gap.
    good = length.squeeze(2)>1.e-8
    gap = torch.where(left>=right,left,right).masked_fill(~good,-torch.inf).max(1).values
    return torch.where(good.any(1),gap,torch.zeros_like(gap))


def nearby(mid):
    # Search by code midpoint, never materialize all pairs of edges.
    n = len(mid)
    cloud = mid.cpu().numpy()
    nbr = cKDTree(cloud).query(cloud,k=min(n,17))[1]
    b = torch.as_tensor(nbr,device=mid.device,dtype=torch.long)
    a = torch.arange(n,device=mid.device)[:,None]
    ids = (torch.minimum(a,b)*n+torch.maximum(a,b))[a!=b].unique()
    return ids//n,ids%n


class EdgeGuard:
    @torch.no_grad()
    def __init__(self,net,x,h,idx,k,scale,seed):
        self.net,self.h = net,h.detach()
        self.x = x/torch.as_tensor(scale,device=x.device,dtype=x.dtype).clamp_min(1.e-16).sqrt()
        self.seed,self.history = seed,[]
        self.groups = []
        if len(x)>=4:
            nbr = neighbors(x,min(4,len(x)-1))
            ids = torch.arange(len(x),device=x.device)
            mutual = (nbr[nbr]==ids[:,None,None]).any(2)&(ids[:,None]<nbr)
            i,j = mutual.nonzero().T
            edges = torch.stack((i,nbr[i,j]),1)
            for chart in range(len(net.moe.experts)):
                active = idx[k==chart]
                mask = torch.zeros_like(ids,dtype=torch.bool)
                mask[active] = True
                e = edges[mask[edges].all(1)]
                if len(e)>=2:
                    self.groups.append((chart,active,e))
        # Capture only fixed-size buffers. Refresh never rebinds them.
        self.ids = idx.new_zeros(len(idx),5)
        self.weights = x.new_zeros(len(idx),3)
        self.refresh(0.)

    @torch.no_grad()
    def refresh(self,progress):
        candidates = []
        for chart,active,edges in self.groups:
            z = self.net.moe.experts[chart].encoder(self.h)
            def radius(p):
                u = p[active]
                return (u-u.mean(0)).square().sum(1).mean().sqrt()
            # Freeze a conversion from coordinate units to observation radii.
            factor = radius(self.x)/radius(z).clamp_min(1.e-6)
            z = z*factor
            i,j = nearby(z[edges].mean(1))
            a,b = edges[i],edges[j]
            keep = (a[:,:,None]!=b[:,None,:]).all((1,2))
            pair = torch.cat((a,b),1)[keep]
            # Project onto the line of centers. A positive gap is a lower
            # bound on the distance between the two observation chords.
            p = self.x[pair]
            v = p[:,1::2]-p[:,::2]
            diff = (p[:,:2]-p[:,2:]).mean(1)
            u = torch.nn.functional.normalize(diff,dim=1)
            sep = diff.norm(dim=1)-.5*(v*u[:,None]).sum(2).abs().sum(1)
            ok = sep>.25*v.norm(dim=2).amax(1).clamp_min(.004)
            pair,sep = pair[ok],sep[ok]
            gap = signed_gap(z[pair])
            den = sep.clamp_min(.01)
            score = (.2*sep-gap)/den
            owner = torch.full_like(pair[:,:1],chart)
            weights = torch.stack((factor.expand_as(sep),.2*sep,den),1)
            candidates.append((torch.cat((pair,owner),1),weights,score))
        n,bad,count = 0,0,0
        if candidates:
            points,w,s = [torch.cat(t) for t in zip(*candidates)]
            n,bad = len(s),int((s>0).sum())
            if n:
                count = min(n,max(32,min(bad,len(self.ids)//4)))
                pool = s.topk(count).indices
                rng = torch.Generator().manual_seed(self.seed+len(self.history))
                order = torch.randperm(len(self.ids),generator=rng).to(pool.device)
                selected = pool[order%count]
                self.ids.copy_(points[selected])
                self.weights.copy_(w[selected])
        if n==0:
            self.ids.zero_()
            self.weights.zero_()
        self.history.append(dict(progress=progress,edges=sum(len(e) for _,_,e in self.groups),
                                 pairs=n,violated=bad,pool=count))

    def loss(self,net,h,a):
        take = a[:32]
        points = self.ids[take]
        factor,target,den = self.weights[take].unbind(1)
        enc = [m.encoder for m in net.moe.experts]
        z = local(enc,points[:,4],h[points[:,:4]])
        gap = signed_gap(z)*factor
        return ((target-gap).relu()/den.clamp_min(.01)).square().mean()
