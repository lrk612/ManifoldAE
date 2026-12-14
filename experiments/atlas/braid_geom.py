"""Align nearby edges before measuring the sign of their transverse gap."""
import torch
from torch.nn.functional import normalize


def dot(x,y):
    return (x*y).sum(-1)


def axis(v):
    """Use both chord directions. No shared orientation is imposed between windows."""
    u = normalize(v[:,:,-1]-v[:,:,0],dim=-1)
    return normalize(u.sum(1),dim=-1),dot(u[:,0],u[:,1])


def align(v,size=5):
    """Invert two sampled longitudinal projections at a common set of positions."""
    if v.ndim!=4 or v.shape[1]!=2 or v.size(2)<2 or size<2:
        raise ValueError('Expected two polylines with at least two vertices.')
    u,cos = axis(v)
    s = dot(v,u[:,None,None])
    a,b = s[:,:,0].amax(1),s[:,:,-1].amin(1)
    span = (s[:,:,-1]-s[:,:,0]).amin(1)
    increasing = (s.diff(dim=2)>1.e-12).all((1,2))
    good = (cos>.5)&increasing&((b-a)>.05*span)
    f = torch.linspace(0.,1.,size,device=s.device,dtype=s.dtype)
    grid = a[:,None,None]+(b-a)[:,None,None]*f
    j = (s[:,:,:,None]<=grid[:,:,None,:]).sum(2).clamp(1,s.size(2)-1)
    left,right = s.gather(2,j-1),s.gather(2,j)
    tau = (j-1+(grid-left)/(right-left).clamp_min(1.e-12))/(s.size(2)-1)
    return good,tau.clamp(0.,1.),cos


def at(v,t):
    n = v.size(2)-1
    i = (n*t).long().clamp(max=n-1)
    def gather(k):
        return v.gather(2,k[...,None].expand(*k.shape,v.size(-1)))
    return torch.lerp(gather(i),gather(i+1),(n*t-i)[...,None])


def normal(v,u):
    return v-dot(v,u).unsqueeze(-1)*u


def offsets(z,u):
    """Project adjacent-trajectory displacements onto the frozen chart normal plane."""
    return normal(z[:,1]-z[:,0],u[:,None])


def flip(w):
    # In two dimensions these vectors are collinear within a given pair.
    if w.size(-1)!=2:
        raise ValueError('A signed crossing count requires two-dimensional charts.')
    a = w[:,0]
    return (dot(w,a[:,None])<0).any(1)


def matched(flags,strata,seed=193):
    """Draw an unconditioned subset with exactly the same stratum counts."""
    if flags.dtype!=torch.bool or flags.shape!=(len(strata),) or strata.ndim!=2:
        raise ValueError('Invalid selection or group shape.')
    # A CPU generator keeps permutation order reproducible across compute devices.
    _,group = strata.unique(dim=0,return_inverse=True)
    counts = torch.bincount(group[flags],minlength=int(group.max())+1)
    perm = torch.randperm(len(group),generator=torch.Generator().manual_seed(seed)).to(group.device)
    order = perm[group[perm].argsort(stable=True)]
    offsets = torch.bincount(group).cumsum(0)-torch.bincount(group)
    k = group[order]
    take = torch.arange(len(k),device=k.device)-offsets[k]<counts[k]
    return order[take]


def risk(z):
    """A low-consistency score for charts of dimension >= 2."""
    w = offsets(z,axis(z)[0])
    length = w.norm(dim=-1).sum(1).clamp_min(1.e-12)
    return 1-w.sum(1).norm(dim=1)/length
