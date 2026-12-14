"""Protect previously passing point and pair tests while fitting the decoded chart."""
import copy
import math

import numpy as np
import torch
from scipy.optimize import minimize

import bounded_shift as shift
from scale_policy import tie_points
from spatial_fit import margins
from verify import encode


def pairs(x,r,delta=None,*,threshold=.8):
    """Find near-active secants, or *every* newly failing secant for a fixed move."""
    result = []
    size = min(512,max(1,2**22//len(x)))
    end = r+delta if delta is not None else None
    for a in range(0,len(x),size):
        def dist(v):
            return torch.cdist(v[a:a+size],v[a:],compute_mode='donot_use_mm_for_euclid_dist')
        dx,dr = dist(x),dist(r)
        flag = dr>=threshold*dx if end is None else (dr<dx)&(dist(end)>=dx)
        i,j = torch.where(torch.triu((dx>1.e-12)&flag,diagonal=1))
        result.append(torch.stack((a+i,a+j),1))
    return torch.cat(result)


def fraction(r,d,bound):
    """Largest common step along a ray, only for constraints met at the origin."""
    norm = lambda v:v.norm(dim=1)
    bound = torch.as_tensor(bound,device=r.device,dtype=r.dtype).expand(len(r))
    use = (norm(r)<=bound)&(norm(r+d)>=bound)&(norm(d)>0.)
    if not use.any():
        return 1.
    a,b,c = r[use],d[use],bound[use]
    # Bisection also handles tangent directions at an active bound.
    lo,hi = torch.zeros_like(c),torch.ones_like(c)
    for _ in range(44):
        t = .5*(lo+hi)
        ok = norm(a+t[:,None]*b)<c
        lo,hi = torch.where(ok,t,lo),torch.where(ok,hi,t)
    return .995*float(lo.min())


def project(B,U,gap):
    """Minimum squared motion with soft halfspace constraints in whitened weights.

    Row i encodes <B_i^T U_i, change> >= gap_i. A small slack term in the
    nonnegative dual keeps the iteration defined even for incompatible rows.
    """
    ok = B.norm(dim=1)>1.e-12
    B,U,gap = B[ok],U[ok],gap[ok]
    if not len(B):
        return B.T@U
    size = B.norm(dim=1)
    B,gap = B/size[:,None],gap/size
    K = (B@B.T)*(U@U.T)
    K.diagonal().add_(.01)
    gram,rhs = K.cpu().numpy(),gap.cpu().numpy()
    def fun(v):
        y = gram@v
        return (.5*y-rhs)@v,y-rhs
    ans = minimize(fun,np.zeros(len(rhs)),method='L-BFGS-B',jac=True,
                   bounds=[(0.,None)]*len(rhs),options=dict(maxiter=100,ftol=1.e-12,gtol=1.e-9))
    p = torch.as_tensor(ans.x,device=B.device)
    if not torch.isfinite(p).all():
        raise ArithmeticError('Nonfinite margin update.')
    return B.T@(p[:,None]*U)


def ball(B,r,bound,limit):
    """Local halfspaces point inward at a violated norm constraint."""
    length = r.norm(dim=1)
    gap = length-bound
    active = torch.where(gap>0)[0]
    if len(active)>limit:
        active = active[(gap[active]/length[active]).topk(limit).indices]
    return B[active],-r[active]/length[active,None],gap[active]


def contact(net,y,B,margin,limit):
    """Move a decoded point toward the intersection of all its original domains."""
    now = margins(net,encode(net,y))
    with torch.enable_grad():
        gap = .5*margin-now.detach()
        i,j = torch.where((margin>0)&(gap>0))
        if len(i)>limit:
            # First rescue exits, then increase the slack of weakly covered points.
            idx = (gap[i,j]+.5*(now.detach()[i,j]<=0)).topk(limit).indices
            i,j = i[idx],j[idx]
        if not len(i):
            return B[:0],y[:0],gap[i,j]
        # A point may have more than one violated target. Differentiate separately.
        z = y[i].detach().requires_grad_(True)
        target = margins(net,encode(net,z)).gather(1,j[:,None])
        grad, = torch.autograd.grad(target.sum(),z)
    size = grad.norm(dim=1)
    ok = size>1.e-12
    return B[i[ok]],grad[ok]/size[ok,None],gap[i[ok],j[ok]]/size[ok]


def refine(net,B,x,y,m,near,p,unit,rounds=6):
    """Iteratively repair the *actual* gate output. The final guard is independent."""
    ids = (m>0).sum(1)>1
    if near is not None:
        i,j = near.T
        dx = (x[i]-x[j]).norm(dim=1)
        before = y-x
        # Leave a buffer of 5% of the original slack, zero when originally failing.
        def cap(a,b):
            return b-.05*(b-a).clamp_min(0.)
        pair_limit = cap((before[i]-before[j]).norm(dim=1),dx)
        point_limit = cap(before.norm(dim=1),unit)
        diff = B[i]-B[j]
    for _ in range(rounds):
        moved = y+B@p
        parts = [contact(net,moved[ids],B[ids],m[ids],192)] if ids.any() else []
        if near is not None:
            r = moved-x
            parts.extend((ball(B,r,point_limit,64),ball(diff,r[i]-r[j],pair_limit,192)))
        if not parts or not any(len(a) for a,_,_ in parts):
            break
        blocks,axes,deficit = (torch.cat(v) for v in zip(*parts))
        # Avoid a remote, flat gate's linear extrapolation dominating the fit.
        update = project(blocks,axes,deficit.clamp_max(unit))
        p = p+.8*update
    return p

def protected(net,x,y,m,layer,unit):
    """Contract one whole chart. Never use a separate scalar per decoded point."""
    r = y-x
    delta = layer(y)
    risk = pairs(x,r,delta)
    a = fraction(r,delta,unit)
    for block in risk.split(max(1,2**22//x.size(1))):
        i,j = block.T
        a = min(a,fraction(r[i]-r[j],delta[i]-delta[j],(x[i]-x[j]).norm(dim=1)))
    mask = (m>0).sum(1)>1
    original = (m[mask]>0)&(margins(net,encode(net,y[mask]))>0) if mask.any() else None
    before = r.square().sum()
    # Check actual nonlinear inclusion, including the source, after scaling.
    for _ in range(15):
        candidate = copy.deepcopy(layer)
        candidate.coeff.mul_(a)
        if (r+a*delta).square().sum()<=before:
            if original is None:
                return candidate,len(risk),a
            v = y[mask]+candidate(y[mask])
            if not (original&(margins(net,encode(net,v))<=0)).any():
                return candidate,len(risk),a
        a *= .5
    fallback = copy.deepcopy(layer)
    fallback.coeff.zero_()
    return fallback,len(risk),0.


def fit_chart(net,x,y,m,n,unit,dtype):
    basis = shift.design(y[:n]) if n>=2 else None
    if basis is None:
        z,_ = shift.blank(y)
        return {k:z for k in TAGS},dict(near=0,risk=0,step=0.,bound=0.)
    origin,width,c,A,gram,chol = basis
    # Keep the original centers and ridge. Only the Hermite observations change.
    field,_ = shift.bounded(basis,torch.cholesky_solve(A.T@(x[:n]-y[:n]),chol))
    E = shift.kernel((y[n:]-origin)/width,c)
    all_sites = torch.cat((A,E))
    L = torch.linalg.cholesky(chol@chol.T+E.T@E)
    B = torch.linalg.solve_triangular(L,all_sites.T,upper=False).T
    p = B.T@(x-y)
    near = pairs(x,y-x)
    if len(near)>150000:
        # The optimization budget is bounded. The final check still uses all pairs.
        idx = torch.linspace(0,len(near)-1,150000,device=x.device).long()
        near = near[idx]
    q = refine(net,B,x,y,m,None,p,unit)
    v = refine(net,B,x,y,m,near,p,unit)
    layers = dict(field=field)
    for name,weights in [('events',p),('land',q),('joint',v)]:
        W = torch.linalg.solve_triangular(L.T,weights,upper=True)
        layers[name],stats = shift.bounded(basis,W)
    # Replay the precision of the deployed weights before checking all pairs.
    native = copy.deepcopy(layers['joint']).to(dtype).double()
    layers['safe'],risk,step = protected(net,x,y,m,native,unit)
    info = dict(near=len(near),risk=risk,step=step,bound=stats['after'])
    return layers,info


TAGS = ('field','events','land','joint','safe')


@torch.no_grad()
def compare(ref,points,tracks=(),reference=None,*,solver=fit_chart,tags=TAGS):
    net = copy.deepcopy(ref).double().eval().requires_grad_(False)
    dtype = next(ref.parameters()).dtype
    reference = points if reference is None else reference
    radius = (reference.double()-reference.double().mean(0)).norm()/math.sqrt(len(reference))
    parts = list(tie_points(net,tracks))
    pts = points.double()
    h = torch.cat([encode(net,p) for p in pts.split(512)])
    m = margins(net,h)
    log,maps = [],{t:[] for t in tags}
    for k,e in enumerate(net.moe.experts):
        ids = m[:,k]>0
        edge = torch.cat([p[(pair==k).any(1)] for p,pair in parts]) if parts else pts[:0]
        x = torch.cat((pts[ids],edge))
        features = torch.cat((h[ids],encode(net,edge))) if len(edge) else h[ids]
        membership = margins(net,features)
        y = torch.cat([net.autoencoder.decode(e(u)[0]) for u in features.split(512)])
        n = len(x)-len(edge)
        layers,info = solver(net,x,y,membership,n,.05*radius,dtype)
        shared = (membership>0).sum(1)>1
        target = membership[shared]>0
        owned = target.clone()
        target[:,k] = False
        obs = torch.arange(len(x),device=x.device)[shared]<n
        base = margins(net,encode(net,y[shared]))>0
        for tag,layer in layers.items():
            detail = info[tag] if tag in info else info
            layer = layer.to(dtype).double()
            maps[tag].append(layer)
            v = y+layer(y)
            inside = margins(net,encode(net,v[shared]))>0
            lost,rescued = base&~inside,~base&inside
            def counts(active):
                return [int((active&t).sum()) for t in (~base,~inside,lost,rescued)]
            a,b,l,r = counts(target&obs[:,None])
            c,d,s,t = counts(target&~obs[:,None])
            log.append(dict(expert=k,tag=tag,n=n,ties=len(edge),**detail,targets=int(target.sum()),
                            old=a,outside=b,lost=l,rescued=r,tie_old=c,tie_outside=d,
                            tie_lost=s,tie_rescued=t,own_lost=int((owned[:,k]&lost[:,k]).sum()),
                            old_mse=float((x-y).square().sum(1).mean()/radius.square()),
                            mse=float((x-v).square().sum(1).mean()/radius.square())))
        print('chart',k,len(x),info,flush=True)
    models = dict(base=ref)
    for tag,group in maps.items():
        models[tag] = shift.install(ref,dict(field=group))['field']
    return models,log
