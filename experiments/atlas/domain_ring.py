"""Search for weak derivatives between observations on local polynomial fits."""
import numpy as np
import torch

from domain_frame import frames,signs,adjust
from prior import graph


def patches(x,basis):
    """Fit normal displacement in scaled tangent coordinates with zero intercept."""
    d = basis.shape[1]
    _,ids = graph(x,32)
    delta = x[ids]-x[:,None]
    radius = np.linalg.norm(delta,axis=2).max(1)
    if np.any(radius<=0):
        raise ValueError('Unresolved neighborhoods.')
    a = delta/radius[:,None,None]
    t = a@basis.transpose(0,2,1)
    normal = a-t@basis
    i,j = np.triu_indices(d)
    features = np.concatenate((t,t[:,:,i]*t[:,:,j]),axis=2)
    coef = np.linalg.pinv(features,rcond=1.e-4)@normal
    return radius,coef


def directions(d):
    if d==1:
        v = np.array([[1.],[-1.]])
    elif d==2:
        a = 2*np.pi*np.arange(12)/12
        v = np.stack((np.cos(a),np.sin(a)),1)
    else:
        a = np.random.default_rng(1).normal(size=(6*d,d))
        v = a/np.linalg.norm(a,axis=1,keepdims=True)
    return np.concatenate([r*v for r in (.35,.65)])


def probe_points(x,b,rad,coef):
    """Keep the graph orientation of the base PCA frame under orthonormalization."""
    d = b.shape[1]
    t = directions(d)
    i,j = np.triu_indices(d)
    u = np.eye(d)
    prod = t[:,i]*t[:,j]
    deriv = t[:,i,None]*u[j]+t[:,j,None]*u[i]
    normal = coef[:,d:]
    v = b+coef[:,:d]
    points = x[:,None]+rad[:,None,None]*(t@v+prod@normal)
    jac = v[:,None]+np.einsum('skd,nkf->nsdf',deriv,normal)
    # The polar factor preserves orientation, even when the PCA basis itself flips.
    eig,r = np.linalg.eigh(jac@jac.swapaxes(-1,-2))
    polar = ((r/np.sqrt(eig)[...,None,:])@r.swapaxes(-1,-2))@jac
    return points,polar


def derivative(e,x,b):
    linear,act,out = e.encoder
    a = linear(torch.as_tensor(x*8).to(linear.weight))
    da = torch.sigmoid(a*act.beta).double().cpu().numpy()
    return (8*b@linear.weight.double().cpu().numpy().T)*da[...,None,:]


@torch.no_grad()
def repair(moe,x,strength,ridge=0.):
    obs = x.cpu().numpy()
    h = (8*x).float()
    logits = moe.gate(h)
    gap = logits.amax(1,keepdim=True)-logits
    d = moe.experts[0].encoder[-1].out_features
    b = frames(obs,d)
    rad,coef = patches(obs,b)
    rows = []
    for k,e in enumerate(moe.experts):
        ids = np.flatnonzero((gap[:,k]<1.5).cpu().numpy())
        linear,act,out = e.encoder
        features = act(linear(h[torch.as_tensor(ids,device=h.device)])).double().cpu().numpy()
        w = out.weight.T.double().cpu().numpy()
        tangent = derivative(e,obs[ids],b[ids])
        orient,bad,cc = signs(obs[ids],b[ids],tangent@w)
        # One adversarial direction per center. Keep the clean support loss unchanged.
        extra,extra_sign = [],[]
        for index in np.array_split(np.arange(len(ids)),max(1,len(ids)//96)):
            ix = ids[index]
            pts,dirs = probe_points(obs[ix],b[ix],rad[ix],coef[ix])
            a = torch.as_tensor(pts*8).to(h)
            g = moe.gate(a.flatten(0,1)).view(len(ix),pts.shape[1],-1)
            mask = (g.amax(-1)-g[:,:,k]<1.5).cpu().numpy()
            jt = derivative(e,pts,dirs)
            jac = jt@w
            val = np.linalg.svd(jac,compute_uv=False)[:,:,-1]
            val *= np.sign(np.linalg.det(jac))*orient[index,None]
            val[~mask] = np.inf
            i = np.flatnonzero(mask.any(1))
            extra.append(jt[i,val[i].argmin(1)])
            extra_sign.append(orient[index[i]])
        all_t = np.concatenate([tangent,*extra])
        all_s = np.concatenate([orient,*extra_sign])
        z = features-features.mean(0)
        update,scale = adjust(z,all_t,w,all_s,strength,ridge=ridge)
        if bad:
            update = w
        out.bias.add_(torch.as_tensor(features.mean(0)@(w-update)).to(out.bias))
        out.weight.copy_(torch.as_tensor(update.T))
        def minimum(a):
            jac = all_t@a
            s = np.linalg.svd(jac,compute_uv=False)[:,-1]
            return (s*np.sign(np.linalg.det(jac))*all_s).min()
        def wrong(a):
            return int(np.sum(np.linalg.det(all_t@a)*all_s<=0))
        rows.append(dict(expert=k,n=len(all_t),components=cc,conflicts=bad,
                         before=wrong(w),after=wrong(update),norm=float(np.linalg.norm(update-w)),min_before=minimum(w),
                         min_after=minimum(update),threshold=scale,
                         move=np.linalg.norm(z@(update-w),axis=1).max()))
    return rows
