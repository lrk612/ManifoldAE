"""Nearest-point conditions on a learned decoder, without true tangent labels."""
import torch

from learn import experts
from verify import encode


def project(t,v):
    """Regularized projection onto the columns of t without a CUDA host sync.

    Orthonormalize [t; sqrt(lambda) I]. The top block Q gives
    Q Q.T = t (t.T t + lambda I)^(-1) t.T for any latent dimension.
    """
    scale = t.square().sum(1).mean(1).clamp_min(1.e-12)
    eye = torch.eye(t.shape[2],dtype=t.dtype,device=t.device)
    basis = torch.cat([t,(1.e-5*scale).sqrt()[:,None,None]*eye],1)
    cols = []
    for u in basis.unbind(2):
        for q in cols:
            u = u-q*(q*u).sum(1,keepdim=True)
        cols.append(torch.nn.functional.normalize(u,dim=1))
    q = torch.stack(cols,2)[:,:t.shape[1]]
    return q@(q.transpose(1,2)@v)


def bundle_loss(net,x,k,z,y,t,span,radius2,noise=None):
    """Penalize tangential error and teach the encoder to ignore small normal offsets."""
    t = t.detach()
    # A closest point on a regular decoder patch has no tangential residual.
    r = (x.detach()-y)[...,None]
    if noise is None:
        return project(t,r).square().sum((1,2)).mean()/radius2
    # Draw in the observed span before removing the decoder's tangent component.
    # Do not differentiate the target,
    # or let the model improve this term by shortening its own target vectors.
    ambient = (noise@span@span.T)[...,None]
    dr,parallel = project(t,torch.cat([r,ambient],2)).unbind(2)
    normal = ambient.squeeze(-1)-parallel.detach()
    # Do not magnify the tiny ridge residual of a purely tangential draw.
    norm = normal.norm(dim=1,keepdim=True)
    usable = norm>1.e-3*ambient.squeeze(-1).norm(dim=1,keepdim=True)
    unit = torch.where(usable,normal/norm.clamp_min(1.e-12),0.)
    delta = .025*radius2.sqrt()*unit
    clean = y.detach()
    probe = torch.cat([clean+delta,clean-delta])
    codes = experts(net.moe,encode(net,probe))[1]
    codes = codes[torch.arange(len(probe),device=x.device),k.repeat(2)]
    change = (codes-z.detach().repeat(2,1)).chunk(2)
    move = t@torch.stack(change,2)
    return (dr.square().sum(1).mean()+.5*move.square().sum((1,2)).mean())/radius2
