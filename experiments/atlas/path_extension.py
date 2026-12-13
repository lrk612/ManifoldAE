"""Extend a training chain only if two masked endpoint probes agree.

Input rows follow the chain found by path_probe.order. The independent
variable is observation arclength. No frame times or validation data are read.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
import torch


HOLDS = (.25,.40)
TOL = .05


def _basis(x,rank=8):
    """Randomized PCA on just the unmasked rows, without a centered N x D copy."""
    center = x.mean(0)
    q = min(rank+8,len(x)-1,x.shape[1])
    generator = torch.Generator(device=x.device).manual_seed(20261213)
    v = torch.randn((x.shape[1],q),dtype=x.dtype,device=x.device,generator=generator)
    for _ in range(3):
        u = torch.linalg.qr(x@v-center@v).Q
        b = x.T@u-center[:,None]*u.sum(0)
        v = torch.linalg.qr(b).Q
    basis = torch.linalg.svd(b,full_matrices=False).U[:,:rank]
    return center,basis


def _project(x,center,basis):
    # Keep the perpendicular error so all distances are in observation space.
    z,off = [],[]
    for block in x.split(128):
        y = block-center
        p = y@basis
        z.append(p)
        off.append((y-p@basis.T).norm(dim=1))
    return torch.cat(z).double().cpu().numpy(),torch.cat(off).double().cpu().numpy()


def _continue(p,arc,horizon,radius):
    """Ridge fit of an affine displacement per fixed arclength increment."""
    # Use up to one knot per original sample. Keep the fit overdetermined.
    m = min(len(p)-1,round(arc[-1]/(.04*radius)))
    if m<4*(p.shape[1]+1):
        return None
    step = arc[-1]/m
    grid = np.linspace(0.,arc[-1],m+1)
    y = CubicSpline(arc,p/radius)(grid[m//2:])
    a = np.column_stack((y[:-1],np.ones(len(y)-1)))
    delta = np.diff(y,axis=0)
    w = np.linalg.solve(a.T@a+1.e-5*np.eye(a.shape[1]),a.T@delta)
    fit = np.linalg.norm(a@w-delta,axis=1)
    n = max(1,round(horizon/step))
    pred = np.empty((n,p.shape[1]))
    point = y[-1]
    bound = 3*np.linalg.norm(p,axis=1).max()/radius
    for i in range(n):
        move = point@w[:-1]+w[-1]
        point = point+move
        speed = np.linalg.norm(move)*radius/step
        # Stop a runaway or collapsing recurrence before it contaminates a fit.
        if not .5<=speed<=2. or np.linalg.norm(point)>bound:
            return None
        pred[i] = point
    return pred*radius,float(np.sqrt(np.mean(fit**2))),step


def _probe(x,arc,reverse,hold):
    # A prefix uses a view into the original tensor. Reverse only small arrays.
    n = int(np.searchsorted(arc,(1-hold)*arc[-1],side='right')) if hold else len(x)
    known = x[-n:] if reverse else x[:n]
    hidden = x[:-n] if reverse else x[n:]
    row = dict(side='prefix' if reverse else 'suffix',holdout=hold,n_fit=n,n_hidden=len(x)-n,
               anchor=None,fit_rms=None,rms=None,max_error=None,
               reverse_rms=None,reverse_max=None,passed=0)
    # A large sampling gap can leave a single anchor or an unbounded horizon.
    if n<12 or arc[n-1]<.5*arc[-1]:
        return row,None
    center,basis = _basis(known)
    p,off = _project(known,center,basis)
    if reverse:
        p,off = p[::-1],off[::-1]
    radius = np.sqrt((np.square(p).sum()+off@off)/n)
    horizon = arc[-1]-arc[n-1] if hold else arc[-1]*max(HOLDS)/(1-max(HOLDS))
    row['anchor'] = float(off[-1]/radius)
    if row['anchor']>TOL:
        return row,None
    fit = _continue(p,arc[:n],horizon,radius)
    if fit is None:
        return row,None
    pred,row['fit_rms'],step = fit
    gap = np.hypot(np.linalg.norm(pred[0]-p[-1]),off[-1])
    if not .5*step<=gap<=2*step or row['fit_rms']>TOL:
        return row,None
    if hold:
        truth,orth = _project(hidden,center,basis)
        # A prediction has zero residual perpendicular to this fitted subspace.
        # The extra coordinate recovers exact distances to off-plane targets.
        a = np.column_stack((truth,orth))
        b = np.column_stack((pred,np.zeros(len(pred))))
        d = cKDTree(b).query(a)[0]/radius
        r = cKDTree(a).query(b)[0]/radius
        row.update(rms=float(np.sqrt(np.mean(d*d))),max_error=float(d.max()),
                   reverse_rms=float(np.sqrt(np.mean(r*r))),reverse_max=float(r.max()),
                   passed=int(max(d.max(),r.max())<=TOL))
        return row,None
    row['passed'] = 1
    if reverse:
        pred = pred[::-1].copy()
    out = torch.as_tensor(pred,device=x.device,dtype=x.dtype)@basis.T
    return row,out.add_(center)


@torch.no_grad()
def extend(x):
    """Return two optional [m,D] blocks for torch.cat((prefix,x,suffix)) and four rows."""
    if x.ndim!=2 or len(x)<12 or not x.shape[1] or x.dtype not in (torch.float32,torch.float64):
        raise ValueError('Need a chain of >=12 float32 or float64 observations.')
    steps = torch.cat([(a-b).norm(dim=1) for a,b in zip(x[1:].split(128),x[:-1].split(128))])
    if not torch.isfinite(steps).all() or (steps<=0).any():
        raise ValueError('Need finite, nonzero chain edges.')
    steps = steps.double().cpu().numpy()
    outputs,records = [],[]
    for reverse in (True,False):
        arc = np.r_[0.,np.cumsum(steps[::-1] if reverse else steps)]
        checks = [_probe(x,arc,reverse,h)[0] for h in HOLDS]
        block = None
        if all(r['passed'] for r in checks):
            _,block = _probe(x,arc,reverse,0.)
        for row in checks:
            row.update(accepted=int(block is not None),count=0 if block is None else len(block))
            records.append(row)
        outputs.append(x[:0] if block is None else block)
    return outputs[0],outputs[1],records
