"""Fit a shared inverse to training tangents and their images under chart changes."""
import torch

from compact_model import features
from domain_frame import Endpoint
from domain_readout import weights
from overlap_inverse import frame,frequency,outputs


def pairs(use):
    """Ordered i -> j at each shared observation, indexed into the full design."""
    src,k = use.nonzero(as_tuple=True)
    a,j = use[src].nonzero(as_tuple=True)
    keep = k[a]!=j
    return a[keep],j[keep]


def jets(fn,x,b):
    # b[n,k] is the kth tangent vector at observation n.
    a = fn(x)
    da = torch.stack([torch.func.jvp(fn,(x,),(v,))[1] for v in b.unbind(1)],1)
    return a,da


def clean(net,x):
    base = net.autoencoder
    if isinstance(getattr(base.enc,'enc',None),Endpoint):
        return 8*x
    return torch.cat([base.enc(u,u.new_full((len(u),1),.01/(.99*base.radius)))
                      for u in x.split(128)])


def design(net,x,b,k,omega):
    """k has one expert per row. The frozen encoder can be nonlinear."""
    def fn(u):
        v = outputs(net.moe,clean(net,u))
        f = v[torch.arange(len(u),device=u.device),k]
        return features(f,omega)
    return jets(fn,x,b)


def gram(a,w):
    return a.T@(a*w[:,None])


def equations(a,da,x,b,r,w):
    """Position plus Hermite rows. Units are fixed by the local training radius."""
    scale = w*(r*.25).square()/b.size(1)
    G,H = gram(a,w),a.T@(x*w[:,None])
    for u,v in zip(da.unbind(1),b.unbind(1)):
        G += gram(u,scale)
        H += u.T@(v*scale[:,None])
    return G,H


def transport(net,omega,w,start,da,j,r):
    # Freeze the landing point and the incoming tangent for one solve.
    # Penalize the difference from the direct path, with both outputs using the new W.
    if not len(j):
        return w.new_zeros((len(w),len(w)))
    axes = net.autoencoder.axes
    project = axes.T@axes
    y = (start@w)@project
    incoming = (da@w)@project
    M = w.new_zeros((len(w),len(w)))
    for block in torch.arange(len(y),device=y.device).split(128):
        v,dv = design(net,y[block],incoming[block],j[block],omega)
        delta = v-start[block]
        d = dv-da[block]
        M += delta.T@delta
        M += gram(d.flatten(0,1),((r[block]*.25).square()/d.size(1)).repeat_interleave(d.size(1)))
    return M


def anchor(net,x,omega,seed,weighting=None):
    """Gate-weighted denoising drift on an independent training noise draw."""
    gen = torch.Generator(device=x.device).manual_seed(8791+seed)
    base = net.autoencoder
    G = x.new_zeros((2*omega.size(1)+x.size(1)+1,)*2)
    H = x.new_zeros((len(G),x.size(1)))
    mass = 0.
    for v in x.split(128):
        t = .8+.19*torch.rand((len(v),1),device=x.device,dtype=x.dtype,generator=gen)
        sigma = (1.-t)/(t*base.radius)
        eps = torch.randn(v.shape,device=x.device,dtype=x.dtype,generator=gen)
        h = base.enc(v+sigma*eps,sigma)
        f = outputs(net.moe,h).flatten(0,1)
        logits = net.moe.gate(h)
        g = logits.softmax(1) if weighting is None else weighting(logits)
        p = (g/(1-t).square()).flatten()
        a = features(f,omega)
        G += gram(a,p)
        H += a.T@(base.dec(f)*p[:,None])
        mass = mass+p.sum()
    return G*(len(x)/mass),H*(len(x)/mass)


def cloud(net,x,b,r,omega):
    h = clean(net,x)
    g = net.moe.gate(h)
    gap = g.amax(1,keepdim=True)-g
    i,k = (gap<6).nonzero(as_tuple=True)
    # Compute the nonlinear endpoint Jacobian once per sample, then select experts.
    def fn(u):
        return features(outputs(net.moe,clean(net,u))[i,k],omega)
    a,da = jets(fn,x,b)
    G,H = equations(a,da,x[i],b[i],r[i],weights(gap[i,k],'core'))
    src,j = pairs(gap<.5)
    target = (gap[i,k]<.5).nonzero().flatten()[src]
    return G,H,(a[target],da[target],j,r[i[target]])


@torch.no_grad()
def family(net,x,d,seed,modes,weighting=None):
    omega = frequency(net.autoencoder.dec.omega,seed)
    b,r = frame(x,d)
    G,H,shared = cloud(net,x,b.mT,r,omega)
    G.diagonal().add_(1.e-7)
    result = {}
    for guarded in (False,True):
        active = [name for name in modes if ('guard' in name)==guarded]
        if not active:
            continue
        A,B = G,H
        if guarded:
            M,V = anchor(net,x,omega,seed,weighting)
            A,B = G+1.e-4*M,H+1.e-4*V
        w = torch.linalg.solve(A,B)
        for n in range(3):
            for name in active:
                if int(name[-1])==n:
                    result[name] = w
            if n==max(int(name[-1]) for name in active):
                break
            correction = transport(net,omega,w,*shared)
            w = torch.linalg.solve(A+correction,B)
    return omega,result,len(shared[2])
