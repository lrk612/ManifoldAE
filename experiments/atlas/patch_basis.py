"""Fit local quadratic radial features on an unordered one-dimensional cloud."""
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import dijkstra
from torch import nn

from prior import graph, farthest, prior


def geometry(x,chain,seed,d=1,k=2):
    """Graph-distance targets for the shared features, not expert coordinates."""
    n = len(x)
    y = x.cpu().numpy()
    if chain:
        # The order is the consensus tree of the shuffled training cloud.
        s = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(y,axis=0),axis=1))]
        feature = s[:,None]
        metric = lambda i: abs(s-s[i])
    else:
        feature = y
        adj,_ = graph(y,32)
        metric = lambda i: dijkstra(adj,indices=i)
    gen = farthest(metric,n,int(np.random.default_rng(seed).integers(n)))
    distances = np.stack([next(gen) for _ in range(64)],1)
    if not np.isfinite(distances).all():
        raise ValueError('Disconnected training graph.')
    # Each channel is the response to one graph landmark.
    h = np.exp(-.5*(distances/(.22*distances.max()))**2)
    h = (h-h.mean(0))/h.std(0).clip(1.e-6)
    targets = prior(feature,d,k,32,seed)
    return torch.as_tensor(h,device=x.device,dtype=x.dtype),targets


def chain_jets(x,h):
    """Second-order position and first-order field at an edge midpoint."""
    direction = x.diff(dim=0)
    size = direction.norm(dim=1,keepdim=True)
    if (size<1.e-9).any():
        raise ValueError('Duplicate points in chain.')
    v = direction/size
    sec = 2*v.diff(dim=0)/(size[1:]+size[:-1])
    acc = .5*(torch.cat((sec[:1],sec))+torch.cat((sec,sec[-1:])))
    return (x[:-1]+x[1:])/2,v,acc,size.square()/4,(h[:-1]+h[1:])/2,h.diff(dim=0)/size


def local_jets(x,h,neighbors):
    """Fit the same fields by local PCA when there is no reliable edge order."""
    a = x.cpu().numpy()
    ids = torch.as_tensor(cKDTree(a).query(a,k=neighbors)[1],device=x.device)
    def block(idx):
        region = x[idx]
        c = region.mean(1)
        dx = region-c[:,None]
        v = dx[torch.arange(len(idx),device=x.device),dx.square().sum(-1).argmax(1)]
        for _ in range(6):
            v = torch.nn.functional.normalize((dx.transpose(1,2)@(dx@v.unsqueeze(-1))).squeeze(-1),dim=-1)
        s = (dx@v[...,None]).squeeze(-1)
        q = s.square().mean(1,keepdim=True).clamp_min(1.e-15)
        m = s.square()-q
        acc = 2*(dx.transpose(1,2)@m[...,None]).squeeze(-1)/m.square().sum(1,keepdim=True).clamp_min(1.e-15)
        acc = acc-v*(v*acc).sum(1,keepdim=True)
        y = h[idx]
        slope = (y.transpose(1,2)@s[...,None]).squeeze(-1)/(neighbors*q)
        return c,v,acc,q,y.mean(1),slope
    return tuple(torch.cat(t) for t in zip(*(block(b) for b in ids.split(256))))


class Response(nn.Module):
    """Smooth attention over local Taylor patches. All distances are in RMS radii."""
    def __init__(self,values,step,mode):
        super().__init__()
        c,v,acc,off,base,slope = values
        for name,value in zip(('c','v','acc','off','base','slope'),values):
            self.register_buffer(name,value.contiguous())
        self.step = step
        self.mode = mode

    def forward(self,x,sigma):
        # Work in float64 to resolve squared distances below 1e-6 at unit radius.
        c,v,b = self.c,self.v,self.acc
        delta = x.square().sum(1,keepdim=True)+c.square().sum(1)-2*(x@c.T)
        var = sigma.square()+(.5*self.step**2)**2
        if self.mode=='point':
            weight = (-.5*delta/var).softmax(1)
            return weight@self.base
        proj = x@v.T-(c*v).sum(1)
        # Squared distance to c + sv + (s^2 - off) b / 2.
        q = proj.square()-self.off.T
        t = x@b.T-(c*b).sum(1)-proj*(v*b).sum(1)
        dist = delta-proj.square()-q*t+.25*q.square()*b.square().sum(1)
        rate = -.5*(dist/var+proj.square()/(sigma.square()+self.step**2))
        weight = rate.softmax(1)
        return weight@self.base+(weight*proj)@self.slope


class Readout(nn.Module):
    """One shared local linear regression in the 64-D output of the experts."""
    def __init__(self,centers,directions,values,slopes,band,second=None):
        super().__init__()
        for name,y in zip(('centers','directions','values','slopes','band'),
                          (centers,directions,values,slopes,band)):
            self.register_buffer(name,y.contiguous())

        self.register_buffer('second',second)

    def forward(self,h):
        x = h.to(self.centers)
        c,v = self.centers,self.directions
        d = x.square().sum(1,keepdim=True)+c.square().sum(1)-2*x@c.T
        a = (x@v.T)-(c*v).sum(1)
        # All branches share the same kernel width.
        w = (-.5*d/self.band.square()).softmax(1)
        y = w@self.values+(a*w)@self.slopes
        if self.second is not None:
            y = y+(a.square()*w)@self.second
        return y.to(h)


def quadratic(x,a,stride):
    """Fit an observation-space quadratic in the tangent of the learned feature."""
    step = float(a.diff(dim=0).norm(dim=1).median())
    half = min(32,(len(x)-1)//2,max(3,round(.06/max(step,1.e-8))))
    anchor = torch.arange(0,len(x),2*stride,device=x.device)
    mid = anchor.clamp(half,len(x)-1-half)
    ids = mid[:,None]+torch.arange(-half,half+1,device=x.device)
    sec = x[ids[:,-1]]-x[ids[:,0]]
    unit = torch.nn.functional.normalize(sec,dim=1)
    scale = sec.norm(dim=1,keepdim=True).clamp_min(1.e-8)
    t = ((x[ids]-x[anchor,None])*unit[:,None]).sum(-1)/scale
    design = torch.stack((torch.ones_like(t),t,t.square()),2)
    gram = design.transpose(1,2)@design
    w = torch.linalg.solve(gram+1.e-10*torch.eye(3,device=x.device),design.transpose(1,2)@a[ids])
    band = scale/half*max(.65*stride,half/5)
    return x[anchor],unit,w[:,0],w[:,1]/scale,band,w[:,2]/scale.square()


def regress(f,y,keep,stride=1,regular=False):
    """Interpolate using local secants sorted by each learned coordinate.

    f is a list of pairs (latent, hidden), one per expert. Neither the gate nor
    the original observation is available to the fitted shared decoder.
    """
    targets = []
    for k,(z,h) in enumerate(f):
        i = torch.where(keep[:,k])[0]
        i = i[z[i,0].argsort()]
        if len(i)<16:
            raise ValueError('Too few training points to fit decoder.')
        x = h[i].double()
        a = y[i].double()
        if regular:
            targets.append(quadratic(x,a,stride))
            continue
        # Use every other point. Each value and slope uses its two neighbours.
        anchor = torch.arange(1,len(i)-1,2*stride,device=x.device)
        left,right = anchor-1,anchor+1
        sec = x[right]-x[left]
        length = sec.norm(dim=1,keepdim=True).clamp_min(1.e-9)
        targets.append((x[anchor],sec/length,a[anchor],(a[right]-a[left])/length,length))
    parts = [torch.cat(p) for p in zip(*targets)]
    if regular:
        return Readout(*parts[:4],parts[4].median().clamp_min(1.e-8),parts[5])
    width = parts[-1].median().clamp_min(1.e-8)*(.65*stride)
    return Readout(*parts[:-1],width)
