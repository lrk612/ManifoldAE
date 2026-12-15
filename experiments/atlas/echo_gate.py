"""Measure the reliability of each expert via a learned metric on feature cycles."""
import torch
from torch import nn


def cycle(base,experts,h):
    latent = torch.stack([m(h)[0] for m in experts],1)
    y = base.decode(latent.flatten(0,1))
    u = base.encode(.99*y,y.new_full((len(y),1),.99))
    return u.reshape_as(latent)-h[:,None],y.unflatten(0,latent.shape[:2])


def affine(dh,dx):
    """Map feature changes to observed displacements. Both inputs are pairs."""
    # Bound each distant expert's leverage. No pair is discarded.
    norm = (dx.square().sum(-1,keepdim=True)+.05**2).rsqrt()
    x = (dh*norm).flatten(0,1).double()
    y = (dx*norm).flatten(0,1).double()
    gram = x.T@x
    scale = gram.trace()*1.e-6
    if not scale>0:
        raise ValueError('No feature variation in the training cycles')
    return torch.linalg.solve(gram+scale*torch.eye(len(gram),device=x.device),x.T@y)


@torch.no_grad()
def fit(net,x):
    """Only the training cloud and its frozen neural reconstructions are used."""
    radius = (x-x.mean(0)).square().sum(1).mean().sqrt()
    if not radius>0:
        raise ValueError('Degenerate observations')
    h = net.autoencoder.encode(.99*x,x.new_full((len(x),1),.99))
    scale = (h-h.mean(0)).square().sum(1).mean().sqrt()
    dh,y = cycle(net.autoencoder,net.moe.experts,h)
    return affine(dh,(y-x[:,None])/radius),scale,radius


def penalty(error,start=.025):
    # A C1 dead zone leaves each well-modelled neighborhood alone.
    return ((error-start).relu()/.0125).square()


class Echo(nn.Module):
    """The prior and all neural transformations remain shared with the atlas."""
    def __init__(self,net,weight,scale,arm):
        super().__init__()
        self.prior = net.moe.gate
        self.base = net.autoencoder
        self.branches = net.moe.experts
        self.register_buffer('weight',weight)
        self.register_buffer('scale',scale)
        self.arm = arm

    def forward(self,h):
        if len(h)>1024:
            return torch.cat([self(x) for x in h.split(1024)])
        delta,_ = cycle(self.base,self.branches,h)
        return self.prior(h)-penalty(risk(delta,self.weight,self.scale,self.arm))


def risk(delta,weight,scale,arm):
    if arm=='metric':
        return (delta@weight).norm(dim=-1)
    if arm=='cycle':
        return delta.norm(dim=-1)/scale
    raise ValueError(arm)
