"""Bound clean reconstruction at every input of each candidate chart.

Affine Taylor terms share the original displacement throughout the network.
Bound nonlinear remainders separately and merge at the d-dimensional bottleneck.
Conclusions concern ideal Softplus in float64 without directed rounding.
"""
import argparse
import csv
import numpy as np
from scipy.special import expit
import torch

from pilot import OUT, load
from certify import _affine, layers, norm, frame, extent, ManifoldDataset, clean_base
from domain import cells0


@torch.no_grad()
def decoders(net):
    d = clean_base(net).decoder
    tail = [(*_affine(d[2]),d[3]),_affine(d[4])]
    return [[(*_affine(e.decoder[0]),e.decoder[1]),
             (*_affine(d[0],e.decoder[2]),d[1]),*tail] for e in net.moe.experts]


def linear(state,layer):
    x,j,e,r,tape = state
    w,b = layer
    return x@w+b,j@w,e@abs(w),r,tape


def act(state,layer):
    w,b,nonlin = layer
    x,j,e,r,tape = linear(state,(w,b))
    if not isinstance(nonlin,torch.nn.Softplus):
        raise ValueError('Use a smooth model.')
    beta = nonlin.beta
    rad = e+extent(j,r)
    y = np.logaddexp(0.,beta*x)/beta
    slope = expit(beta*x)
    # A convex function lies above the tangent. Its largest residual on a
    # scalar interval occurs at one of the endpoints.
    left = np.logaddexp(0.,beta*(x-rad))/beta-y+slope*rad
    right = np.logaddexp(0.,beta*(x+rad))/beta-y-slope*rad
    local = np.maximum(0.,np.maximum(left,right))+1.e-13
    return y,j*slope[:,None],slope*e+local,r,tape+[(w,slope,local)]


def compress(state,last):
    """Transport each layer's uncertainty through the signed downstream maps."""
    y,j,_,r,tape = state
    w,b = last
    delta,back = 0.,w.T
    for i in range(len(tape)-1,-1,-1):
        a,slope,local = tape[i]
        delta = delta+(local[:,None,:]@abs(back).swapaxes(-1,-2)).squeeze(1)
        if i:
            back = (back*slope[:,None])@a.T
    return y@w+b,j@w,delta,r,[]


def subset(state,i):
    x,j,e,r,tape = state
    return x[i],j[i],e[i],r[i],[(w,s[i],a[i]) for w,s,a in tape]


def inspect(name,cells,h,model,decoder,pr,margin):
    if not np.isfinite(margin) or margin<0:
        raise ValueError('The logit margin must be finite and nonnegative.')
    common,gate,experts = model
    x,q,r = frame(name,cells,h)
    state = x,q,np.zeros_like(x),r,[]
    for layer in common:
        state = act(state,layer)
    s,j,e,_,_ = linear(act(state,gate[0]),gate[1])
    ds = e+extent(j,r)
    if not np.isfinite(s+ds).all():
        raise FloatingPointError(name)
    viable = s+ds >= (s-ds).max(1,keepdims=True)-margin-1.e-10
    if not viable.any(1).all():
        raise ArithmeticError('No candidate expert in a nonempty cell.')
    worst = np.zeros(len(x))
    for k,(first,last) in enumerate(experts):
        i = np.flatnonzero(viable[:,k])
        if not len(i):
            continue
        sub = compress(act(subset(state,i),first),last)
        for layer in decoder[k][:-1]:
            sub = act(sub,layer)
        y,j,e,_,_ = linear(sub,decoder[k][-1])
        # Keep the shared linear part of R(x)-x; bounding the two images
        # independently would lose cancellation along tangent directions.
        delta = j-q[i]@pr
        d = 1 if name=='circle' else 2
        tangent = np.sqrt(np.sum(delta[:,:d]**2,axis=(1,2)))
        normal = np.sqrt(np.sum(delta[:,d:]**2,axis=(1,2)))
        upper = norm(y-x[i]@pr)+norm(e)+tangent*r[i,0]+normal*r[i,1]
        worst[i] = np.maximum(worst[i],upper)
    return worst


def run(net,name,start,depth,cap,margin,tolerance,batch):
    if (start<16 or depth<0 or cap<1 or batch<1 or not np.isfinite(tolerance)
            or tolerance<=0 or not np.isfinite(margin) or margin<0):
        raise ValueError('Invalid grid, margin, tolerance or subdivision budget.')
    seed = getattr(net,'data_seed',1)
    pr = ManifoldDataset(name,high_dim=64,seed=seed).projection_matrix.T.astype(float)
    model = layers(net,name)
    decoder = decoders(net)
    if name=='circle':
        h = np.pi/start
        cells = ((np.arange(start)+.5)*2*h)[:,None]
        offsets = np.array([[-1],[1]])
    else:
        cells,h = cells0(name,start)
        offsets = np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
        if name=='sphere':
            offsets = np.c_[np.zeros(4),offsets]
    # Use the exact RMS radii under uniform sampling of the surface parameters.
    # For the Mobius strip E[||x||^2]=1+E[v^2]. For Klein it is 5/9.
    radius = dict(circle=1.,sphere=1.,torus=np.sqrt(1.25),mobius=np.sqrt(13./12.),
                  klein=np.sqrt(5./9.))[name]
    upper,leaves = 0.,0
    for level in range(depth+1):
        bounds = np.concatenate([inspect(name,cells[i:i+batch],h,model,decoder,pr,margin)
                                 for i in range(0,len(cells),batch)])/radius
        if not np.isfinite(bounds).all():
            raise FloatingPointError(name)
        pending = bounds>=tolerance
        upper = max(upper,bounds[~pending].max(initial=0.))
        leaves += int((~pending).sum())
        print(name,level,len(cells),'unresolved',int(pending.sum()),'upper',upper,
              'quantiles',np.quantile(bounds,[.5,.95,1]),flush=True)
        if not pending.any() or level==depth or pending.sum()*len(offsets)>cap:
            break
        h /= 2
        cells = (cells[pending,None]+offsets[None]*h).reshape(-1,cells.shape[1])
    return dict(name=name,margin=margin,tolerance=tolerance,radius=radius,level=level,
                resolved=leaves,unresolved=int(pending.sum()),max_resolved=upper,
                global_bound=max(upper,float(bounds.max())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('names',nargs='+',choices=['circle','sphere','torus','mobius','klein'])
    p.add_argument('--start',type=int,default=64)
    p.add_argument('--margin',type=float,default=.5)
    p.add_argument('--tolerance',type=float,default=.05)
    p.add_argument('--depth',type=int,default=5)
    p.add_argument('--cap',type=int,default=300000)
    p.add_argument('--batch',type=int,default=512)
    cfg=p.parse_args()
    torch.set_num_threads(1)
    for name in cfg.names:
        model = load(name,cfg.tag).double().eval()
        row = run(model,name,cfg.start,cfg.depth,cfg.cap,cfg.margin,cfg.tolerance,cfg.batch)
        path = OUT/cfg.tag/f'inverse_{name}_{cfg.margin:g}.csv'
        with path.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=row.keys())
            writer.writeheader()
            writer.writerow(row)
