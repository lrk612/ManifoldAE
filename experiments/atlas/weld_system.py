"""Coupled least squares on the expert codes. Unknowns are decoder coefficients only."""
import torch
from torch import nn

from chart_regression import centers


class Residual(nn.Module):
    def __init__(self,mean,W,c,width,coef):
        super().__init__()
        for k,v in dict(mean=mean,W=W,c=c,width=width,coef=coef).items():
            self.register_buffer(k,v)

    def design(self,z):
        u = (z-self.mean)@self.W
        d = (u[:,None]-self.c)/self.width[None,:,None]
        a = torch.exp(-.5*d.square().sum(2))
        return a/(.05+a.sum(1,keepdim=True))

    def forward(self,z):
        return self.design(z)@self.coef


def basis(z,seam,width,count):
    """Whiten with training codes. Allocate at most half the centers to contacts."""
    if count<2 or z.ndim!=2 or not len(z) or z.shape[1:]!=seam.shape[1:]:
        raise ValueError('Invalid training codes.')
    mean = z.mean(0)
    eig,U = torch.linalg.eigh((z-mean).T@(z-mean)/len(z))
    W = (U*eig.clamp_min(1.e-7*eig[-1].clamp_min(1.e-6)).rsqrt())@U.T
    u = (z-mean)@W
    a = (seam-mean)@W
    special = centers(a,min(count//2,(len(a)+3)//4)) if len(a) else a
    common = centers(u,min(count-len(special),max(1,(len(u)+7)//8)))
    c = torch.unique(torch.cat((special,common)),dim=0)
    if not len(c):
        c = u[:1]
    def dist(v):
        return torch.cdist(c,v,compute_mode='donot_use_mm_for_euclid_dist')
    radius = dist(u).kthvalue(min(16,len(u)),dim=1).values
    other = dist(c).kthvalue(min(2,len(c)),dim=1).values
    r = torch.maximum(.75*other,.75*radius).clamp_min(.02)
    return Residual(mean,W,c,r,z.new_zeros(len(c),width))


def directions(train,x,d):
    """Equal energy per principal direction, scaled by local neighborhood size."""
    if not 1<=d<=min(16,len(train),train.size(1)):
        raise ValueError('Invalid dimension.')
    blocks = []
    for u in x.split(256):
        dist = torch.cdist(u,train,compute_mode='donot_use_mm_for_euclid_dist')
        idx = dist.topk(min(16,len(train)),largest=False).indices
        dx = train[idx]-u[:,None]
        eig,V = torch.linalg.eigh(dx@dx.mT)
        energy = eig.clamp_min(0.).sum(1,keepdim=True)
        valid = eig[:,-d,None]
        ok = valid>energy*1.e-12
        q = V[:,:,-d:].mT@dx
        scale = (energy/(dx.size(1)*d)).sqrt()
        a = scale/eig[:,-d:].clamp_min(torch.finfo(dx.dtype).tiny).sqrt()
        blocks.append(q*torch.where(ok,a,0.)[...,None])
    return torch.cat(blocks)


def moments(A,r,weight):
    """Normal equations for minimizing row-weighted squared residuals r + A W."""
    if A.ndim!=2 or r.ndim!=2 or weight.shape!=(len(A),) or len(A)!=len(r):
        raise ValueError('Rows must be paired.')
    AT = A.T*weight
    return AT@A,-AT@r


def coupling(F,R,weights,anchor):
    """Paired disagreement plus a target per side, using the same row weights."""
    if F.ndim!=3 or R.ndim!=3 or F.shape[:2]!=R.shape[:2] or F.shape[1]!=2:
        raise ValueError('Expected pairs of design vectors and residuals.')
    a,b = F.unbind(1)
    u,v = R.unbind(1)
    M,g = moments(a-b,u-v,weights)
    if anchor:
        H,h = moments(F.flatten(0,1),R.flatten(0,1),weights.repeat_interleave(2))
        M += .5*anchor*H
        g += .5*anchor*h
    return M,g


def system(widths,obs):
    n = sum(widths)
    lhs = torch.eye(n,device=obs.device,dtype=obs.dtype)*(.01/n)
    return lhs,obs.new_zeros(n,obs.size(1))


def solve(*equations):
    lhs,rhs = map(sum,zip(*equations))
    coef = torch.linalg.solve(lhs,rhs)
    if not torch.isfinite(coef).all():
        raise ArithmeticError('Invalid coupled decoder fit.')
    return coef
