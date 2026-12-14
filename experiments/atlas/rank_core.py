"""How much of two tangent estimates and their chord can one plane retain?"""
import numpy as np
import torch
from torch.nn.functional import normalize


@torch.no_grad()
def frames(reference,points,d,k):
    """Centered local PCA, excluding coincident observations. Never use chart labels."""
    if (reference.ndim!=2 or points.ndim!=2 or points.size(1)!=reference.size(1)
            or not 0<d<reference.size(1) or not d<k<len(reference)
            or reference.dtype!=points.dtype or reference.device!=points.device):
        raise ValueError('Invalid tangent estimation problem.')
    axes,gaps = [],[]
    for x in points.split(256):
        distance = torch.cdist(x,reference,compute_mode='donot_use_mm_for_euclid_dist')
        dist,i = distance.masked_fill_(distance<1.e-10,torch.inf).topk(k,largest=False)
        if not torch.isfinite(dist).all():
            raise ValueError('Insufficient noncoincident neighbors.')
        v = reference[i].cpu().numpy()
        _,s,t = np.linalg.svd(v-v.mean(1,keepdims=True),full_matrices=False)
        if (s[:,d-1]<=s[:,0]*1.e-12).any():
            raise ValueError('Insufficient local dimension.')
        axes.append(torch.from_numpy(t[:,:d,:].copy()).transpose(1,2))
        gaps.append(torch.from_numpy(1.-s[:,d]/s[:,d-1]))
    return torch.cat(axes).to(points),torch.cat(gaps).to(points)


def geometry(basis,w,plane=None):
    """Optimal squared errors use unscaled sums. RMS columns divide by direction count."""
    if (basis.ndim!=4 or basis.size(1)!=2 or w.shape!=(len(basis),basis.size(2))
            or not torch.isfinite(w).all() or (w.norm(dim=1)<=1.e-14).any()):
        raise ValueError('Expected two local frames and a nonzero chord per row.')
    d = basis.size(-1)
    v = normalize(w,dim=1)
    a,b = basis.unbind(1)
    t = torch.cat([a,b],2)
    all_dirs = torch.cat([t,v[:,:,None]],2)

    def remaining(q):
        # The small Gram matrix has the same nonzero spectrum as q q^T.
        gram = q.transpose(1,2)@q
        return torch.linalg.eigvalsh(gram)[:,:-d].clamp_min(0).sum(1)
    first,total = remaining(t),remaining(all_dirs)
    along = (v[:,None,None]@basis).square().sum(-1).mean(1)[:,0]
    cosine = (a.transpose(1,2)@b).square().sum((1,2))/d
    out = dict(pair=(first/(2*d)).sqrt(),tail=(total/(2*d+1)).sqrt(),
               turn=(1.-cosine).clamp_min(0).sqrt(),normal=(1.-along).clamp_min(0).sqrt(),
               extra=total-first)
    tol = 1.e-8 if w.dtype==torch.double else 1.e-4
    if ((out['extra'] < -tol)|(out['extra']>1.+tol)).any():
        raise ArithmeticError('Inconsistent nested spectral residuals.')
    if plane is not None:
        if plane.shape!=a.shape:
            raise ValueError('Wrong decoder dimension.')
        r = all_dirs-plane@(plane.transpose(1,2)@all_dirs)
        loss = r.square().sum((1,2))
        if (loss<total-tol).any():
            raise ArithmeticError('Projection violates the optimal residual bound.')
        out.update(actual=(loss/(2*d+1)).sqrt(),waste=loss-total,
                   tangent=(r[:,:,:-1].square().sum((1,2))/(2*d)).sqrt(),
                   chord=r[:,:,-1].norm(dim=1))
    return out
