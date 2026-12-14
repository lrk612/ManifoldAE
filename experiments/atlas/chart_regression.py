"""Smooth residual maps trained separately on the d-dimensional expert codes."""
import copy
import torch
from torch import nn

from verify import encode


def terms(u,degree):
    cols = [torch.ones_like(u[...,:1]),u]
    if degree==2:
        i,j = torch.triu_indices(u.size(-1),u.size(-1),device=u.device)
        cols.append(u[...,i]*u[...,j])
    return torch.cat(cols,-1)


def centers(z,count):
    """Deterministic farthest-first selection, ignoring coincident centers."""
    idx = []
    r = (z-z.mean(0)).square().sum(1)
    for _ in range(min(count,len(z))):
        i = int(r.argmax())
        if float(r[i])<1.e-16:
            break
        idx.append(i)
        d = (z-z[i]).square().sum(1)
        r = d if len(idx)==1 else torch.minimum(r,d)
    return z[idx]


class Regression(nn.Module):
    def __init__(self,origin,precondition,c,r,coef,degree):
        super().__init__()
        self.degree = degree
        for k,v in zip(('origin','precondition','c','r','coef'),(origin,precondition,c,r,coef)):
            self.register_buffer(k,v)

    def design(self,z):
        x = (z.to(self.c)-self.origin)@self.precondition
        u = (x[:,None]-self.c)/self.r[None,:,None]
        w = (-.5*u.square().sum(2)).exp()
        # Keep the residual small outside the training support. No nearest-neighbor
        # decision is made at inference, including on the seam between local fits.
        a = (w/(.05+w.sum(1,keepdim=True))).unsqueeze(-1)*terms(u,self.degree)
        return a.flatten(1)

    def forward(self,z):
        if not len(self.c):
            return z.new_zeros((len(z),self.coef.size(-1)))
        return (self.design(z)@self.coef.flatten(0,1)).to(z)


@torch.no_grad()
def regress(z,target,degree,neighbors=32,max_centers=256):
    """Training-only local polynomial fits with an affine whitening transform."""
    if degree not in (1,2) or neighbors<4 or max_centers<1 or z.ndim!=2 or len(target)!=len(z):
        raise ValueError('Invalid chart regression data.')
    z,y = z.double(),target.double()
    n,d = z.shape
    origin = z.mean(0) if n else z.new_zeros(d)
    x = z-origin
    eig,U = torch.linalg.eigh(x.T@x/max(n,1))
    scale = eig.clamp_min(1.e-8*eig[-1].clamp_min(1.e-6)).rsqrt()
    norm = (U*scale)@U.T
    x = x@norm
    count = min(max_centers,max(8,(n+7)//8))
    c = centers(x,count) if n>=2*d+2 else x[:0]
    if not len(c):
        return Regression(origin,norm,c,x.new_empty(0),y.new_empty((0,0,y.size(1))),degree)
    dist = torch.cdist(c,x,compute_mode='donot_use_mm_for_euclid_dist')
    k = min(n,max(neighbors,2*(d+2)*(d+1)))
    gap,idx = dist.topk(min(3*k,n),largest=False)
    r = (.5*gap[:,k-1]).clamp_min(1.e-5)
    u = (x[idx]-c[:,None])/r[:,None,None]
    a = terms(u,degree)
    weight = (-.5*u.square().sum(2)).exp()
    weight /= weight.sum(1,keepdim=True)
    lhs = a.mT@(weight[:,:,None]*a)
    # Shrink unstable directions, not the constant intercept.
    lhs.diagonal(dim1=1,dim2=2)[:,1:].add_(.003)
    coef = torch.linalg.solve(lhs,a.mT@(weight[:,:,None]*y[idx]))
    if not torch.isfinite(coef).all():
        raise ArithmeticError('Nonfinite regression.')
    return Regression(origin,norm,c,r,coef,degree)


class Branch(nn.Module):
    def __init__(self,decoder,correction):
        super().__init__()
        self.decoder,self.correction = decoder,correction

    def forward(self,z):
        return torch.cat((self.decoder(z),self.correction(z)),1)


class Shared(nn.Module):
    """The corrected D sees only the output of one chart at a time."""
    def __init__(self,base,width):
        super().__init__()
        self.base,self.width = base,width

    def encode(self,x,t):
        return self.base.encode(x,t)

    def forward(self,x,t):
        return self.base(x,t)

    def decode(self,f):
        return self.base.decode(f[:,:-self.width])+f[:,-self.width:]


@torch.no_grad()
def install(net,corrections,width):
    model = copy.deepcopy(net)
    if len(corrections)!=len(model.moe.experts):
        raise ValueError('Need one correction per expert.')
    for e,correction in zip(model.moe.experts,corrections):
        e.decoder = Branch(e.decoder,correction)
    model.autoencoder = Shared(model.autoencoder,width)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def build(net,x):
    base = copy.deepcopy(net).double().eval()
    x = x.double()
    h = torch.cat([encode(base,v) for v in x.split(256)])
    logits = base.moe.gate(h)
    use = logits.amax(1,keepdim=True)-logits<.5
    models,log = {'base':net},[]
    for tag,degree in [('linear',1),('quadratic',2)]:
        maps = []
        for k,e in enumerate(base.moe.experts):
            ids = use[:,k]
            f,z = e(h[ids])
            residual = x[ids]-base.autoencoder.decode(f)
            model = regress(z,residual,degree)
            remaining = residual-model(z)
            log.append(dict(tag=tag,expert=k,n=len(z),d=z.size(1),centers=len(model.c),
                            before=float(residual.norm()),after=float(remaining.norm())))
            maps.append(model)
        models[tag] = install(net,maps,x.size(1))
    return models,log
