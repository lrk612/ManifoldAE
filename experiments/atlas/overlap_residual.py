"""Decompose support failures on a held-out surface without changing its overlap."""
import torch

from topology import _mesh
from verify import encode


def split(residual,basis):
    """basis is batched, with orthonormal columns in observation space."""
    b = basis.transpose(1,2)
    tangent = (basis@(b@residual[...,None])).squeeze(-1)
    return tangent,residual-tangent


def slack(scores,target):
    """Positive exactly when the specified expert is in the open candidate set."""
    return .5+scores.gather(1,target[:,None])[:,0]-scores.amax(1)


@torch.no_grad()
def decompose(net,x,basis):
    h = encode(net,x)
    g = net.moe.gate(h)
    use = g.amax(1,keepdim=True)-g<.5
    records = []
    for i,e in enumerate(net.moe.experts):
        both = use & use[:,i,None]
        both[:,i] = False
        idx,j = both.nonzero(as_tuple=True)
        if not len(j):
            continue
        u = x[idx]
        y = net.autoencoder.decode(e(h[idx])[0])
        tangent,normal = split(y-u,basis[idx])
        parts = [slack(g[idx],j)]
        for q in (y,u+tangent,u+normal):
            parts.append(slack(net.moe.gate(encode(net,q)),j))
        records.append(torch.stack([*parts,tangent.norm(dim=1),normal.norm(dim=1)],1))
    full = torch.cat(records)
    if not torch.isfinite(full).all() or (full[:,0]<=0).any():
        raise ArithmeticError('Invalid initial margins.')
    m,final,t,n,rt,rn = full.unbind(1)
    fail = final<=0
    return dict(pairs=len(m),lost=int(fail.sum()),near=int((m<.05).sum()),
                near_lost=int((fail&(m<.05)).sum()),lost_max=float(m[fail].max()) if fail.any() else 0.,
                tangent_only=int((fail&(t<=0)&(n>0)).sum()),
                normal_only=int((fail&(t>0)&(n<=0)).sum()),
                either=int((fail&(t<=0)&(n<=0)).sum()),neither=int((fail&(t>0)&(n>0)).sum()),
                tangent_lost=int((t<=0).sum()),normal_lost=int((n<=0).sum()),
                tangent_rms=float(rt.square().mean().sqrt()),normal_rms=float(rn.square().mean().sqrt()),
                worst_shift=float((m-final).abs().max()))


def points(p,name,n=96):
    x,basis = _mesh(name,n)[:2]
    a = torch.as_tensor(p.info['ds'].projection_matrix,dtype=torch.double)
    b = torch.linalg.qr(a@torch.as_tensor(basis),mode='reduced').Q
    return torch.as_tensor(x)@a.T,b
