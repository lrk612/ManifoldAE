"""Sufficient radial test for topology between vertices of a learned chart.

A point inside is an anchor. Wherever an active logit difference vanishes,
require its derivative toward the anchor to be strictly positive. Thus each
ray can leave only once. Cut seams of the universal cover must be outside;
on the sphere use great circles and exclude the antipode. For the strip this
test implies contractibility but does not count physical edge components.
Float64 bounds on ideal Softplus, not an outward-rounded proof.
"""
import argparse
import csv
import numpy as np
from scipy.optimize import linprog
import torch
from certify import frame, layers, hidden, norm
from pair_bound import directions, tangent
from pilot import load, OUT

TAU = 2*np.pi


def cells0(name,n):
    if name=='sphere':
        u = (np.arange(n)+.5)*2/n-1
        return np.stack(np.meshgrid(np.arange(6),u,u),-1).reshape(-1,3),1./n
    u = (np.arange(n)+.5)*TAU/n
    v = u-np.pi if name=='mobius' else u
    return np.stack(np.meshgrid(u,v),-1).reshape(-1,2),np.pi/n


def logits(model,x):
    for w,b,act in model[0]+[model[1][0]]:
        x = np.logaddexp(0.,act.beta*(x@w+b))/act.beta
    w,b = model[1][1]
    return x@w+b


def enclosure(name,cells,h,model):
    x,q,r = frame(name,cells,h)
    state = x,np.zeros_like(x),q,np.zeros_like(q),r,[]
    for layer in model[0]+[model[1][0]]:
        state = hidden(state,layer)
    if name=='sphere':
        w,b = model[1][1]
        y,_,j,_,_,tape = state
        jac = j@w
        err,back = 0.,w.T
        for a,slope,local in reversed(tape):
            err = err + local@abs(back).swapaxes(-1,-2)
            back = (back*slope[:,None])@a.T
        # The spherical tangent gradient is P_x grad l. A cap of radius r
        # perturbs the orthogonal projector by at most sin(r) <= r.
        mid = q[:,:2].swapaxes(1,2)@jac[:,:2]
        radius = norm(err)+r[:,2:3]*norm(jac)
        return x,y@w+b,(norm(mid)+radius)*r[:,2:3],mid,radius[:,None,:]
    speed,turn = directions(name,cells,h,r)
    val,jac,err = tangent(state,model[1][1],turn)
    # Convert the two unit directional derivatives into parameter derivatives.
    u,v = cells.T
    if name=='torus':
        mid,dev = 1+.5*np.cos(v),.5*h
    elif name=='klein':
        mid,dev = np.hypot(2+np.cos(v),.5*np.sin(v))/3,h/3
    else:
        v = v/TAU
        mid,dev = np.hypot(1+v*np.cos(u/2),v/2),(.25+1.5/TAU)*h
    scale = np.c_[mid,speed[:,1]][:,:,None]
    rad = scale*err
    rad[:,0] += dev*(abs(jac[:,0])+err[:,0])
    grad = scale*jac
    return cells,val,h*(abs(grad)+rad).sum(1),grad,rad


def lift(name,xy,origin):
    """One representative per cell, including the twisted seam."""
    v = xy.copy()
    sign = np.ones_like(v)
    if name!='sphere':
        offset = np.floor((v[:,0]-origin[0]+np.pi)/TAU)
        v[:,0] -= offset*TAU
        if name!='torus':
            sign[:,1] = np.where(offset%2,-1,1)
            v[:,1] *= sign[:,1]
        if name!='mobius':
            v[:,1] -= TAU*np.floor((v[:,1]-origin[1]+np.pi)/TAU)
    return v,sign


def center(values,h):
    # Place the cut at a grid edge in the largest uncovered interval.
    u = np.sort(values%TAU)
    widths = np.diff(np.r_[u,u[0]+TAU])
    i = widths.argmax()
    cut = np.round((u[i]+widths[i]/2)/(2*h))*2*h
    return cut-np.pi


def anchor(name,model,h,xy,s,grad,k,m):
    """Use a finite grid only to propose a witness. Subsequent bounds check it."""
    own = s[:,k]+m >= s.max(1)
    if not own.any():
        return None,None
    globe = name=='sphere'
    origin = np.zeros(xy.shape[1])
    if not globe:
        origin[0] = center(xy[own,0],h)
        if name!='mobius':
            origin[1] = center(lift(name,xy[own],origin)[0][:,1],h)
    p,sign = lift(name,xy,origin)
    other = s.copy()
    other[:,k] = -np.inf
    j = other.argmax(1)
    i = np.arange(len(j))
    grad = (grad[:,:,k]-grad[i,:,j])*sign
    length = norm(grad)
    near = abs(s[:,k]-s[i,j]+m) < 1.5*h*length
    if not near.any():
        return origin,None
    g = grad[near]/length[near,None]
    rhs = np.zeros(len(g)) if globe else (g*p[near]).sum(1)
    limit = [(-1,1)]*3 if globe else [(v-np.pi+.001,v+np.pi-.001) for v in origin]
    lp = linprog([0.]*g.shape[1]+[-1.],A_ub=np.c_[-g,np.ones(len(g))],b_ub=-rhs,
                 bounds=limit+[(None,None)],method='highs')
    if not lp.success:
        return origin,None
    a = lp.x[:-1]
    if globe:
        if np.linalg.norm(a)<1.e-9:
            return origin,None
        a = a/np.linalg.norm(a)
        v = logits(model,np.stack([a,-a]))
        if v[1,k]+m>=v[1].max()-1.e-10:
            return origin,None
    else:
        v = logits(model,frame(name,a[None],h)[0])
    if v[0,k]+m<=np.delete(v[0],k).max()+1.e-10:
        return origin,None
    return origin,a


def unresolved(name,xy,h,s,ds,grad,err,k,m,origin,a):
    """Flag possible wall contacts or boundary points without an inward cone."""
    lower,upper = s-ds-1.e-11,s+ds+1.e-11
    possible = upper[:,k]+m>=lower.max(1)
    p,sign = lift(name,xy,origin)
    globe = name=='sphere'
    if globe:
        bad = np.zeros(len(s),bool)
    else:
        edge = abs(p-origin)+h>=np.pi-1.e-10
        bad = possible & (edge[:,0] if name=='mobius' else edge.any(1))
    tie = possible[:,None] & (upper>=lower[:,k:k+1]+m)
    tie[:,k] = False
    i,j = np.where(tie)
    g = (grad[i,:,k]-grad[i,:,j])*sign[i]
    e = err[i,:,k]+err[i,:,j]
    if globe:
        # a is unit and P_x grad l is tangent, so dotting with a is sufficient.
        derivative = g@a-e[:,0]
    else:
        ray = a-p[i]
        derivative = (g*ray-e*abs(ray)-(abs(g)+e)*h).sum(1)
    bad[i[derivative<=1.e-10]] = True
    return bad


def run(net,name,n,depth,margin,cap):
    if n<16 or depth<0 or cap<n or not np.isfinite(margin) or margin<=0:
        raise ValueError('Use n >= 16, depth >= 0, cap >= n and a finite positive margin.')
    model = layers(net,name)
    cells,h = cells0(name,n)
    offsets = np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
    if name=='sphere':
        offsets = np.c_[np.zeros(4),offsets]
    trials = {}
    for level in range(depth+1):
        blocks = [enclosure(name,cells[i:i+384],h,model) for i in range(0,len(cells),384)]
        xy,s,ds,j,e = map(np.concatenate,zip(*blocks))
        del blocks
        if not all(np.isfinite(x).all() for x in [s,ds,j,e]):
            raise FloatingPointError(name)
        if level==0:
            for k in range(s.shape[1]):
                for m in [0.,margin]:
                    origin,a = anchor(name,model,h,xy,s,j,k,m)
                    trials[k,m] = [origin,a,-1]
        next_level = np.zeros(len(cells),bool)
        for (k,m),state in trials.items():
            origin,a,last = state
            if a is None or last==0:
                continue
            bad = unresolved(name,xy,h,s,ds,j,e,k,m,origin,a)
            next_level |= bad
            state[2] = int(bad.sum())
        print(name,level,len(cells),int(next_level.sum()),[v[2] for v in trials.values()],flush=True)
        if not next_level.any() or level==depth or next_level.sum()*4>cap:
            break
        h /= 2
        cells = (cells[next_level,None]+offsets[None]*h).reshape(-1,cells.shape[1])
    for (k,m),(origin,a,last) in trials.items():
        yield dict(name=name,expert=k,margin=m,level=level,unresolved=last,
                   radial_pass=int(last==0),anchor='' if a is None else ' '.join(map(str,a)),
                   origin='' if origin is None else ' '.join(map(str,origin)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tags',nargs='+')
    p.add_argument('--names',nargs='+',default=['sphere','torus','mobius','klein'])
    p.add_argument('--n',type=int,default=64)
    p.add_argument('--depth',type=int,default=7)
    p.add_argument('--margin',type=float,default=.5)
    p.add_argument('--cap',type=int,default=90000)
    cfg = p.parse_args()
    torch.set_num_threads(1)
    for tag in cfg.tags:
        for name in cfg.names:
            net = load(name,tag).double().eval()
            rows = list(run(net,name,cfg.n,cfg.depth,cfg.margin,cfg.cap))
            path = OUT/tag/f'radial_{name}_{cfg.n}_{cfg.margin:g}.csv'
            with path.open('w',newline='') as f:
                writer = csv.DictWriter(f,fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
