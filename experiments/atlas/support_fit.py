"""Constrain the destination of decoded training neighbors without changing the gate."""
import torch

from compact_model import features
from overlap_inverse import frame,frequency,outputs
from prior import graph
from transport_fit import anchor,clean,cloud,pairs


def arc(a,b,u,v,t):
    """Cubic through a,b. Endpoint velocities are chord projections on local tangents."""
    d = b-a
    def project(q):
        return (q@(q.mT@d[...,None])).squeeze(2)
    return a+t*d+t*(1-t)*((1-t)*(project(u)-d)-t*(project(v)-d))


def scores(net,x):
    s = net.moe.gate(clean(net,x))
    return .5+s-s.amax(1,keepdim=True)


def margin(net,x,j):
    return scores(net,x).gather(1,j[:,None])[:,0]


def sites(net,x,b,r):
    """Locate candidate boundaries only along short edges of the training cloud."""
    idx = torch.as_tensor(graph(x.cpu().numpy(),8)[1],device=x.device)
    ids = torch.arange(len(x),device=x.device)[:,None].expand_as(idx)
    edges = torch.unique(torch.stack((ids,idx),2).flatten(0,1).sort(1).values,dim=0)
    p,q = edges.T
    keep = (x[p]-x[q]).norm(dim=1)<=torch.minimum(r[p],r[q])
    p,q = p[keep],q[keep]
    m = scores(net,x)
    row,j = ((m[p]>0)!=(m[q]>0)).nonzero(as_tuple=True)
    u,v = p[row],q[row]
    flip = m[u,j]<=0
    u,v = torch.where(flip,v,u),torch.where(flip,u,v)
    def between(a,c,t):
        return arc(x[a],x[c],b[a],b[c],t)
    lo = x.new_zeros((len(u),1))
    hi = torch.ones_like(lo)
    if len(u):
        for _ in range(18):
            t = .5*(lo+hi)
            inside = margin(net,between(u,v,t),j)>0
            lo,hi = torch.where(inside[:,None],t,lo),torch.where(inside[:,None],hi,t)
    # Keep the last interior endpoint, including pairs at triple junctions.
    mid = between(p,q,.5)
    boundary = between(u,v,lo)
    y = torch.cat((x,mid,boundary))
    support = scores(net,y)>0
    a,k = support.nonzero(as_tuple=True)
    s,dest = pairs(support)
    return y[a[s]],k[s],dest,len(u)


def constraints(net,omega,y,k,j):
    h = clean(net,y)
    f = outputs(net.moe,h)[torch.arange(len(k),device=k.device),k]
    a = features(f,omega)
    # Only a small interior margin. Do not reward routing a sample away from its owner.
    target = .001+margin(net,y,j).clamp(0.,.05)*.5
    return a,target


def dual(M,a,n,need,penalty):
    """Minimum quadratic change with squared one-sided slack. M is a Cholesky factor."""
    basis = torch.cholesky_solve(a.T,M)
    kernel = (a@basis)*(n@n.T)
    kernel = (kernel+kernel.T)*.5
    kernel.diagonal().add_(1./penalty)
    L = kernel.abs().sum(1).max().clamp_min(1.e-10)
    alpha = y = torch.zeros_like(need)
    for step in range(96):
        update = (y+(need-kernel@y)/L).clamp_min(0.)
        y = update+(step/(step+3.))*(update-alpha)
        alpha = update
    return basis@(alpha[:,None]*n)


def correct(net,chol,w,a,j,target,penalty,steps=5):
    """Linearize the current margin. Projection into the learned PCA span is explicit."""
    current = w
    axes = net.autoencoder.axes
    project = axes.T@axes
    for _ in range(steps):
        y = (a@current)@project
        need = target-margin(net,y,j)
        idx = torch.where(need>0)[0]
        if not len(idx):
            break
        if len(idx)>768:
            idx = idx[need[idx].topk(768).indices]
        with torch.enable_grad():
            v = y[idx].detach().requires_grad_()
            grad, = torch.autograd.grad(margin(net,v,j[idx]).sum(),v)
        direction = grad@project.T
        scale = direction.norm(dim=1).clamp_min(1.e-10)
        inc = dual(chol,a[idx],direction/scale[:,None],need[idx]/scale,penalty)
        current = current+inc
    return current


@torch.no_grad()
def family(net,x,d,seed,modes):
    omega = frequency(net.autoencoder.dec.omega,seed)
    b,r = frame(x,d)
    G,H,shared = cloud(net,x,b.mT,r,omega)
    G.diagonal().add_(1.e-7)
    N,V = anchor(net,x,omega,seed)
    G,H = G+1.e-4*N,H+1.e-4*V
    y,k,j,crossings = sites(net,x,b,r)
    print('arcs',crossings,'ordered probes',len(k),flush=True)
    a,target = constraints(net,omega,y,k,j)
    result = {}
    w = torch.linalg.solve(G,H)
    chol = torch.linalg.cholesky(G)
    for mode in modes:
        if mode=='guard':
            result[mode] = w
        else:
            beta = float(mode)
            result[mode] = correct(net,chol,w,a,j,target,beta)
        s = margin(net,(a@result[mode])@(net.autoencoder.axes.T@net.autoencoder.axes),j)
        print('training',mode,int((s<=0).sum()),int((s<target).sum()),flush=True)
    return omega,result,len(shared[2])


if __name__=='__main__':
    from transport_check import arguments,screen
    p = arguments()
    p.add_argument('--modes',nargs='+',default=['guard','1','32','1024'])
    screen(p.parse_args(),family)
