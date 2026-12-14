"""Convex calibration of a smooth scalar on each frozen chart, using only training data."""
import numpy as np
import torch
from scipy.optimize import minimize


def coefficients(x,r,d):
    """Screen by the four corners of [0,1]^2, then keep exact two-scalar quadratics."""
    v = r+d
    pairs = []
    for start in range(0,len(x),256):
        def dist(a,b):
            return torch.cdist(a[start:start+256],b[start:],compute_mode='donot_use_mm_for_euclid_dist')
        dx = dist(x,x)
        accept = torch.triu((dx>1.e-12)&(dist(r,r)<dx),diagonal=1)
        # A convex function cannot exceed its largest vertex value on a box.
        threat = (dist(v,v)>=dx)|(dist(r,v)>=dx)|(dist(v,r)>=dx)
        i,j = torch.where(accept&threat)
        pairs.append(torch.stack((i+start,j+start),1))
    return torch.cat(pairs).unbind(1)


def constraints(x,r,d,bound,extra):
    i,j = coefficients(x,r,d)
    n = len(i)
    # Store ||u + a p + b q||² - radius². Each row only accesses two amplitudes.
    def quad(u,p,q,radius):
        dot = lambda a,b:(a*b).sum(1)
        c = torch.stack((dot(p,p),2*dot(p,q),dot(q,q),2*dot(u,p),2*dot(u,q),
                         dot(u,u)-radius**2),1)
        return c/c.abs().amax(1,keepdim=True).clamp_min(1.e-300)
    rows = []
    block = min(32768,max(1,2**21//x.size(1)))
    for a,b in zip(i.split(block),j.split(block)):
        rows.append(quad(r[a]-r[b],d[a],-d[b],(x[a]-x[b]).norm(dim=1)))
    points = torch.where((r.norm(dim=1)<=bound)&((r+d).norm(dim=1)>=bound))[0]
    for p in points.split(block):
        rows.append(quad(r[p],d[p],d[p]*0.,bound))
    i,j = torch.cat((i,points)),torch.cat((j,points))
    ordinary = len(i)
    if extra is not None:
        ids = torch.where(extra<1.)[0]
        c = r.new_zeros((len(ids),6))
        c[:,3],c[:,5] = 1.,-extra[ids]
        rows.append(c)
        i,j = torch.cat((i,ids)),torch.cat((j,ids))
    C = torch.cat(rows)
    # Rounding at the feasible boundary must leave zero in the feasible set.
    C[:,5].clamp_max_(0.)
    if not torch.isfinite(C).all():
        raise ValueError('Nonfinite training constraints.')
    return i,j,C,n,ordinary


def violation(c,a,b):
    A,B,C,D,E,F = c.unbind(1)
    return a*(A*a+B*b+D)+b*(C*b+E)+F


def ray(c,a,b):
    """Make one joint move from the feasible origin. Never clip individual observations."""
    ids = torch.where(violation(c,a,b)>=-1.e-12)[0]
    if not len(ids):
        return 1.
    c,a,b = c[ids],a[ids],b[ids]
    # A zero increment on an already tight upper bound imposes no restriction.
    nonzero = (a!=0)|(b!=0)
    if not nonzero.any():
        return 1.
    q = c[nonzero]
    v,w = a[nonzero],b[nonzero]
    lo,hi = torch.zeros_like(v),torch.ones_like(v)
    for _ in range(44):
        mid = .5*(lo+hi)
        ok = violation(q,mid*v,mid*w)<0
        lo,hi = torch.where(ok,mid,lo),torch.where(ok,hi,mid)
    return float(lo.min())*(1.-1.e-6)


def optimize(G,h,B,i,j,C,iterations):
    """Solve small restricted problems. Check every screened constraint after each solve."""
    g,t = G.cpu().numpy(),h.cpu().numpy()
    def loss(z):
        grad = g@z
        return (.5*grad+t)@z,grad+t

    def con(index):
        U,V = (B[a[index]].cpu().numpy() for a in (i,j))
        a,b,c,d,e,f = C[index].cpu().numpy().T
        def fun(z):
            u,v = U@z,V@z
            return -(u*(a*u+b*v+d)+v*(c*v+e)+f)
        def jac(z):
            u,v = U@z,V@z
            return -(2*a*u+b*v+d)[:,None]*U-(2*c*v+b*u+e)[:,None]*V
        return dict(type='ineq',fun=fun,jac=jac)

    beta = np.zeros(len(t))
    active = i[:0]
    for _ in range(12):
        ans = minimize(loss,beta,method='SLSQP',jac=True,bounds=[(0.,1.)]*len(t),
                       constraints=[con(active)] if len(active) else (),
                       options={'ftol':1.e-10,'maxiter':iterations})
        if not np.isfinite(ans.x).all():
            raise ArithmeticError('Nonfinite local optimizer step.')
        beta = ans.x.clip(0.,1.)
        out = torch.as_tensor(beta,device=B.device)
        s = B@out
        err = violation(C,s[i],s[j])
        ids = torch.where(err>1.e-9)[0]
        if not len(ids) or len(active)>=384:
            break
        chosen = ids[err[ids].topk(min(len(ids),32)).indices]
        new = torch.unique(torch.cat((active,chosen)))
        if len(new)==len(active):
            break
        active = new
    return out,len(active),int(ans.success)


@torch.no_grad()
def solve(x,r,d,B,w,bound,extra=None,*,iterations=160):
    """Weighted least squares over a partition of unity with an admissible constant fallback."""
    if (x.ndim!=2 or not len(x) or x.shape!=r.shape or x.shape!=d.shape or B.ndim!=2
            or len(B)!=len(x) or not B.size(1) or w.shape!=(len(x),) or not 0.<bound<float('inf')
            or any(a.dtype!=torch.double or not torch.isfinite(a).all() for a in (x,r,d,B,w))
            or (w<=0).any() or (B<0).any() or (B.sum(1)-1).abs().max()>1.e-9
            or extra is not None and (extra.shape!=w.shape or not ((extra>=0)&(extra<=1)).all())):
        raise ValueError('Invalid spatial calibration data.')
    i,j,C,pairs,n = constraints(x,r,d,bound,extra)
    G = B.T@((w*d.square().sum(1))[:,None]*B)
    h = B.T@(w*(r*d).sum(1))
    size = max(float(G.sum()),float(h.abs().sum()),1.e-30)
    G,h = G/size,h/size
    ls = (-h.sum()/G.sum()).clamp(0.,1.) if G.sum()>0 else h.new_zeros(())
    out = {}
    for tag in (('constant','local','protected') if extra is not None else ('constant','local')):
        m = len(i) if tag=='protected' else n
        u,v,c = i[:m],j[:m],C[:m]
        ones = h.new_ones(m)
        scalar = min(float(ls),ray(c,ones,ones))
        common = torch.full_like(h,scalar)
        beta,used,success,shrink = common,0,1,1.
        if tag!='constant':
            candidate,used,success = optimize(G,h,B,u,v,c,iterations)
            if tag=='protected':
                candidate[(B[extra==0.]>0.).any(0)] = 0.
            s = B@candidate
            shrink = ray(c,s[u],s[v])
            candidate = candidate*shrink
            # Choose on training loss alone, even if an iteration limit was reached.
            def loss(t):
                return (.5*(G@t)+h)@t
            if loss(candidate)<loss(common):
                beta = candidate
        s = B@beta
        if (violation(c,s[u],s[v])>1.e-10).any():
            raise ArithmeticError('Lost feasibility after scaling.')
        out[tag] = beta,dict(threats=pairs,point_caps=n-pairs,active=used,converged=success,
                             safe=scalar,shrink=shrink,minimum=float(s.min()),mean=float(s.mean()),
                             maximum=float(s.max()),before=float((w*r.square().sum(1)).sum()),
                             after=float((w*(r+s[:,None]*d).square().sum(1)).sum()))
    return out
