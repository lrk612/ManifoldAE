"""Learn a smooth projection from zeros and normal derivatives on training data."""
import torch
from torch import nn

from compact_model import features


class Field(nn.Module):
    def __init__(self,omega,readout):
        super().__init__()
        self.register_buffer('omega',omega)
        self.register_buffer('readout',readout)

    def forward(self,x):
        u = x.to(self.omega)
        return (u-features(u,self.omega)@self.readout).to(x)


def equations(x,b,r,omega):
    """Minimize ||N(x)||² + (r/4)² ||DN(x) - (I - BBᵀ)||²_F / d."""
    n,m = x.shape
    if b.shape[:2]!=(n,m) or b.shape[-1]<1 or r.shape!=(n,):
        raise ValueError('Expected tangent frames [n,m,d] and radii [n].')
    a = features(x,omega)
    phase = x@omega
    axes = torch.cat((omega,omega,torch.eye(m,device=x.device,dtype=x.dtype),x.new_zeros(m,1)),1)
    # The gradient of feature j at sample i factors as slope[i,j] * axes[:,j].
    slope = torch.cat((phase.cos(),-phase.sin(),torch.ones_like(x),x.new_zeros(n,1)),1)
    w = ((r*.25).square()/b.size(-1))[:,None]
    grad = w*slope
    gram = a.T@a+(slope.T@grad)*(axes.T@axes)
    rhs = grad.sum(0)[:,None]*axes.T
    for v in b.unbind(2):
        rhs -= (grad*(v@axes)).T@v
    return gram,rhs


@torch.no_grad()
def fit(x,b,r,seed,band=3.,width=768):
    if not all(torch.isfinite(u).all() for u in (x,b,r)) or not (r>0).all():
        raise ValueError('Need finite observations, resolved tangents and positive radii.')
    gen = torch.Generator().manual_seed(22177+seed)
    omega = torch.randn(x.size(1),width,dtype=torch.double,generator=gen).to(x)*band
    G,H = equations(x,b,r,omega)
    G.diagonal().add_(1.e-7)
    return Field(omega,torch.linalg.solve(G,H))
