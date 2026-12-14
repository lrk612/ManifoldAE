"""Protect previously valid training points and graph secants of a receiving chart."""
import copy

import numpy as np
from scipy.optimize import minimize
import torch

from arc_gate import features
from landing_fit import fraction


def neighbors(x,z,k=24):
    """Undirected union of observation and whitened-code kNN, without self loops."""
    n = len(x)
    keys = []
    for data in (x,z):
        for a in range(0,n,256):
            dist = torch.cdist(data[a:a+256],data,compute_mode='donot_use_mm_for_euclid_dist')
            dist[:,a:].fill_diagonal_(torch.inf)
            j = dist.topk(min(k,n-1),largest=False).indices
            i = torch.arange(a,a+len(j),device=j.device)[:,None]
            keys.append((torch.minimum(i,j)*n+torch.maximum(i,j)).flatten())
    key = torch.unique(torch.cat(keys))
    return key//n,key%n


def project(initial,B,r,radius):
    """Dual of min ||P-initial||²/2 subject to row balls ||r+BP|| <= radius."""
    norm = B.norm(dim=1).clamp_min(1.e-12)
    B,r,R = (u.cpu().numpy() for u in (B/norm[:,None],r/norm[:,None],radius/norm))
    ref = initial.cpu().numpy()
    eye = np.eye(len(ref))
    def weights(lam):
        left = B.T*lam
        return np.linalg.solve(eye+left@B,ref-left@r)
    def objective(lam):
        P = weights(lam)
        grad = .5*(R**2-((r+B@P)**2).sum(1))
        return lam@grad-.5*((P-ref)**2).sum(),grad
    ans = minimize(objective,np.zeros(len(B)),jac=True,bounds=[(0.,None)]*len(B),
                   method='L-BFGS-B',options=dict(maxiter=60,ftol=1.e-12,gtol=1.e-10))
    return torch.as_tensor(weights(ans.x),device=initial.device)


@torch.no_grad()
def protect(layer,z,primary,obs,residual,unit):
    """Keep all old passing rows. residual = old output - observation.

    The active-set projection is approximate. The final common ray step and
    independent replay use every eligible row, including unselected edges.
    """
    result = copy.deepcopy(layer)
    w = (primary-layer.mean)@layer.W
    i,j = neighbors(obs,w)
    dx = (obs[i]-obs[j]).norm(dim=1)
    keep = dx>1.e-12
    i,j,dx = i[keep],j[keep],dx[keep]
    n = len(obs)
    def rows(v):
        return torch.cat([v,v[i]-v[j]])
    r = rows(residual)
    bound = torch.cat([dx.new_full((n,),.05/unit),dx])
    old = r.norm(dim=1)
    def passing(length):
        return torch.cat([length[:n]<=bound[:n],length[n:]<bound[n:]])
    valid = passing(old)
    def audit(delta):
        length = rows(residual+delta).norm(dim=1)
        if not torch.isfinite(length).all():
            raise ArithmeticError('Nonfinite receiver residual.')
        failed = valid&~passing(length)
        return int(failed[:n].sum()),int(failed[n:].sum())
    raw = layer(primary)
    raw_lost,raw_added = audit(raw)
    alpha,active = 1.,0
    if raw_lost or raw_added:
        # Whiten by the original ridge Hessian so projection minimizes the
        # increase in the receiver objective, independently of code dimension.
        A = features(w,layer.c,layer.r)
        F = features((z-layer.mean)@layer.W,layer.c,layer.r)
        H = F.T@F+4.*(A.T@A)
        H.diagonal().add_(.1)
        L = torch.linalg.cholesky(H)
        B = torch.linalg.solve_triangular(L,A.T,upper=False).T
        P = initial = L.T@layer.coef
        # Leave a small interior buffer when the old solution has slack.
        limit = bound-.05*(bound-old).relu()
        used = torch.zeros_like(valid)
        for _ in range(5):
            error = rows(residual+B@P).norm(dim=1)
            excess = ((error-limit)/bound).masked_fill(~valid|used,0.)
            for a,b,k in [(0,n,48),(n,len(valid),112)]:
                value,idx = excess[a:b].topk(min(k,b-a))
                used[a+idx[value>0]] = True
            count = int(used.sum())
            if count==active:
                break
            active = count
            pick = used[n:]
            block = torch.cat([B[used[:n]],B[i[pick]]-B[j[pick]]])
            P = project(initial,block,r[used],limit[used])
        result.coef.copy_(torch.linalg.solve_triangular(L.T,P,upper=True))
        delta = rows(result(primary))
        hit = valid&~passing((r+delta).norm(dim=1))
        alpha = fraction(r[hit],delta[hit],bound[hit])
        result.coef.mul_(alpha)
    for _ in range(12):
        lost,added = audit(result(primary))
        if not lost and not added:
            break
        result.coef.mul_(.5)
        alpha *= .5
    else:
        result.coef.zero_()
        alpha = 0.
        lost,added = audit(result(primary))
    return result,dict(n=n,edges=len(i),valid=int(valid[:n].sum()),valid_edges=int(valid[n:].sum()),
                       raw_lost=raw_lost,raw_added=raw_added,active=active,
                       lost=lost,added=added,alpha=alpha)
