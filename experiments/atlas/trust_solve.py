"""Constrained update in the metric of the velocity and drift objective."""
import numpy as np
from scipy.optimize import minimize
import torch


class Budget:
    """Minimize 1/2 u^T H u - b^T u with a quadratic error cap and optional cuts.

    The cap is 1/2 u^T R u - g^T u <= 0. H is positive definite, R is
    positive semidefinite. Diagonalize R after whitening by H, once per chart.
    """
    def __init__(self,H,b,R,g):
        L = torch.linalg.cholesky(H)
        left = torch.linalg.solve_triangular(L,R,upper=False)
        diag,Q = torch.linalg.eigh(torch.linalg.solve_triangular(L,left.T,upper=False))
        if diag.min() < -1.e-7*diag.abs().max().clamp_min(1.):
            raise ValueError('Invalid reconstruction metric.')
        transform = torch.linalg.solve_triangular(L.T,Q,upper=True)
        raw = transform.T@b.flatten()
        size = raw.norm().clamp_min(1.e-14)
        self.map = transform*size
        self.shape = b.shape
        self.p = (raw/size).cpu().numpy()
        self.g = ((transform.T@g.flatten())/size).cpu().numpy()
        self.diag = diag.clamp_min(0.).cpu().numpy()
        # Avoid exhausting the multiplier bracket if the cap uses tiny units.
        peak = max(self.diag.max(),np.abs(self.g).max())
        self.units = peak if 0.<peak<1.e-7 or peak>1.e7 else 1.
        self.diag = self.diag/self.units
        self.g = self.g/self.units
        self.G = np.empty((0,len(raw)))
        self.h = np.empty(0)

    def add(self,rows,upper):
        """Include only cuts retaining the feasible zero update."""
        if not torch.isfinite(upper).all() or not torch.isfinite(rows).all() or (upper<0).any():
            raise ValueError('Invalid separating plane.')
        G = rows.reshape(len(upper),self.map.size(0))@self.map
        scale = G.norm(dim=1)
        ok = scale>1.e-16
        self.G = np.vstack((self.G,(G[ok]/scale[ok,None]).cpu().numpy()))
        self.h = np.r_[self.h,(upper[ok]/scale[ok]).cpu().numpy()]

    def point(self,lam):
        return (self.p+lam[0]*self.g-self.G.T@lam[1:])/(1.+lam[0]*self.diag)

    def dual(self,lam):
        z = self.point(lam)
        value = .5*(z@(z*(1.+lam[0]*self.diag)))+self.h@lam[1:]
        grad = np.r_[(self.g-.5*self.diag*z)@z,self.h-self.G@z]
        return value,grad

    def solve(self):
        initial = np.zeros(1+len(self.h))
        # Find the cap multiplier without any cuts by a monotone scalar solve.
        def excess(mu):
            z = (self.p+mu*self.g)/(1.+mu*self.diag)
            return (.5*self.diag*z-self.g)@z
        if excess(0.)>0.:
            lo,hi = 0.,1.
            while hi<1.e15 and excess(hi)>0.:
                hi *= 2.
            if excess(hi)>1.e-15:
                raise ArithmeticError('Unbracketed reconstruction constraint.')
            for _ in range(50):
                mid = (lo+hi)*.5
                if excess(mid)>0.:
                    lo = mid
                else:
                    hi = mid
            initial[0] = hi
        lam = initial
        if len(self.h):
            fit = minimize(self.dual,initial,jac=True,bounds=[(0.,None)]*len(lam),
                           method='L-BFGS-B',options=dict(maxiter=240,gtol=1.e-10,ftol=1.e-14))
            lam = fit.x
        z = self.point(lam)
        if not np.isfinite(z).all():
            raise ArithmeticError('Nonfinite dual solution.')
        return (self.map@self.map.new_tensor(z)).view(self.shape),float(lam[0]/self.units)


def planes(A,T,x,r,old,coef,indices,pairs,unit):
    """Tangent cuts for currently violated point and secant norms.

    r and old are actual observation residuals. T is the decoder derivative
    with respect to whitened coordinates at the current trial. The origin
    remains feasible even if a tangent overestimates the error there.
    """
    i,j = pairs.T
    def diff(y):
        return torch.cat([y[indices],y[i]-y[j]])
    v = diff(r)
    bound = torch.cat([x.new_full((len(indices),),.05/unit),(x[i]-x[j]).norm(dim=1)])
    length = v.norm(dim=1)
    direction = v/length.clamp_min(1.e-20)[:,None]
    def gradient(ids,n):
        proj = (T[ids].transpose(1,2)@n[...,None]).squeeze(-1)
        return (A[ids,:,None]*proj[:,None,:]).flatten(1)
    rows = gradient(torch.cat([indices,i]),direction)
    rows[len(indices):] -= gradient(j,direction[len(indices):])
    slack = (bound-diff(old).norm(dim=1)).clamp_min(0.)
    limit = bound-.05*slack
    upper = (rows@coef.flatten()+limit-length).clamp_min(0.)
    return rows,upper
