"""Analytic design for the last shared affine layer. All rows come from training points."""
import numpy as np
import torch

from pilot import neighbors
from learn import experts
from verify import encode


def augment(a):
    return torch.cat((a,torch.ones_like(a[...,:1])),-1)


def maps(net,x):
    """Stop at the last affine layer, *after* each expert's nonlinear decode."""
    h = encode(net,x)
    scores = net.moe.gate(h)
    f = experts(net.moe,h)[0]
    y = net.autoencoder.decoder[:-1](f.flatten(0,1)).unflatten(0,scores.shape)
    return augment(y),scores


def linearize(net,x,v):
    (a,s),(da,ds) = torch.func.jvp(lambda u:maps(net,u),(x,),(v,))
    p = s.softmax(1)
    dp = p*(ds-(p*ds).sum(1,keepdim=True))
    frozen = (p[:,:,None]*da).sum(1)
    # Centering cancels the constant term since the probabilities sum to one.
    centered = a-(p[:,:,None]*a).sum(1,keepdim=True)
    return da,frozen,frozen+(dp[:,:,None]*centered).sum(1)


def frame(x,d):
    """Orthonormal global span and reliable directions in each 32-point neighborhood."""
    _,s,v = torch.linalg.svd(x-x.mean(0),full_matrices=False)
    span = v[s>1.e-5*s[0]]
    if len(span)<d:
        raise ValueError('Training span below requested dimension.')
    idx = neighbors(x,31)
    local = torch.cat([x[:,None],x[idx]],1)@span.T
    local = (local-local.mean(1,keepdim=True)).cpu().numpy()
    _,val,b = np.linalg.svd(local,full_matrices=False)
    keep = val[:,:d]>.05*val[:,0:1]
    return span,torch.as_tensor(b[:,:d].copy(),device=x.device),torch.as_tensor(keep,device=x.device)


@torch.no_grad()
def matrices(net,x,d):
    # Cache only candidate branches and the two mixture derivatives, never N*K*r rows.
    span,b,keep = frame(x,d)
    a,s = maps(net,x)
    mask = s.amax(1,keepdim=True)-s<.5
    ix,k = torch.where(mask)
    da,stop,total = [],[],[]
    for v in span:
        chunks = [linearize(net,u,v.expand_as(u)) for u in x.split(256)]
        part,f,g = (torch.cat(q) for q in zip(*chunks))
        da.append(part[ix,k])
        stop.append(f)
        total.append(g)
    single,frozen,full = (torch.stack(q,1) for q in (da,stop,total))
    # Match observed anchor positions and the two endpoint assignments on graph edges.
    i = neighbors(x,8)
    owner = s.argmax(1)
    seam = torch.zeros_like(mask)
    seam.scatter_(1,owner[i],True)
    seam &= ~mask
    left,right = torch.where(seam)
    p = s.softmax(1)
    soft = (a*p[:,:,None]).sum(1)
    mono = (b[ix]@single)[keep[ix]]
    exact = (b@span)[keep]
    return dict(span=span,keep=keep,branches=single,mixture=full,
                point=(a[ix,k],x[ix]),edge=(a[left,right],x[left]),soft=(soft,x),
                branch=(mono,(b[ix]@span)[keep[ix]]),
                frozen=((b@frozen)[keep],exact),full=((b@full)[keep],exact))


@torch.no_grad()
def noise_rows(net,x,ts,seed):
    """Protect the early global decoder as well as each selected late branch."""
    rng = torch.Generator(device=x.device).manual_seed(seed)
    obs = x.repeat(2,1)
    t = .01+.98*torch.rand((len(obs),1),device=x.device,dtype=x.dtype,generator=rng)
    noisy = t*obs+(1-t)*torch.randn(obs.shape,device=x.device,dtype=x.dtype,generator=rng)
    h = net.autoencoder.encode(noisy,t)
    p = net.moe.gate(h).softmax(1)
    ids = (p.cumsum(1)<torch.rand((len(obs),1),device=x.device,dtype=x.dtype,generator=rng)).sum(1).clamp_max(p.size(1)-1)
    selected = experts(net.moe,h)[0][torch.arange(len(obs),device=x.device),ids]
    return augment(net.autoencoder.decoder[:-1](torch.where(t<ts,h,selected)))


def fit_system(m,w,noise,radius,mode):
    """Solve for a change in output weights, with noise drift and ridge penalties."""
    lhs = 5.e-5*torch.eye(len(w),device=w.device,dtype=w.dtype)
    rhs = torch.zeros_like(w)
    def add(a,y,weight):
        if len(a):
            lhs.addmm_(a.T,a,alpha=weight/len(a))
            rhs.addmm_(a.T,y-a@w,alpha=weight/len(a))
    add(*m['point'],1.)
    add(*m['edge'],.15)
    add(*m['soft'],.5)
    add(noise,noise@w,.5)
    length2 = (.025*radius)**2
    if mode!='value':
        add(*m['branch'],length2)
    if mode in ('frozen','full'):
        add(*m[mode],length2)
    inv = torch.linalg.inv(lhs)
    return (w+inv@rhs).cpu().numpy(),inv.cpu().numpy()
