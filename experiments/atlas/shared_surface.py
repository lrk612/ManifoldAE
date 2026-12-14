"""Use the same observation-space surface estimate in every chart decoder."""
import copy
import math

import torch
from torch import nn

from chart_regression import centers


def features(q):
    # Tensor square, including both off-diagonals, so ridge regression is
    # invariant to rotations/reflections of a local PCA basis.
    return torch.cat((q,(q[...,None]*q[...,None,:]).flatten(-2)),-1)


@torch.no_grad()
def fit(x,d,count=192,k=64):
    if not (x.ndim==2 and len(x)>d+1 and 0<d<x.size(1)):
        raise ValueError('Insufficient ambient or sample dimension.')
    x = x.double().cpu()
    mean = x.mean(0)
    radius = (x-mean).norm()/math.sqrt(len(x))
    if not torch.isfinite(radius) or radius<=0:
        raise ValueError('Degenerate training cloud.')
    x = (x-mean)/radius
    c = centers(x,count)
    if len(c)<2:
        raise ValueError('Need distinct anchors.')
    spacing = torch.cdist(c,c,compute_mode='donot_use_mm_for_euclid_dist').kthvalue(2,dim=1).values
    width = .6*spacing.median()
    dist = torch.cdist(c,x,compute_mode='donot_use_mm_for_euclid_dist')
    idx = dist.topk(min(k,len(x)),largest=False).indices
    u = x[idx]-c[:,None]
    # Local tangent from the training neighbourhood about the anchor itself.
    _,s,V = torch.linalg.svd(u,full_matrices=False)
    if width<=0 or (s[:,d-1]<=1.e-12).any():
        raise ArithmeticError('Unresolved local span.')
    Q = V[:,:d].mT
    length = u.square().sum(2).mean(1).sqrt()
    q = (u@Q)/length[:,None,None]
    A = features(q)
    G = A.mT@A
    ridge = .001*G.diagonal(dim1=1,dim2=2).mean(1)
    eye = torch.eye(G.size(1),dtype=x.dtype)
    normal = u-(u@Q)@Q.mT
    W = torch.linalg.solve(G+ridge[:,None,None]*eye,A.mT@normal)
    stats = dict(n=len(x),centers=len(c),neighbors=idx.size(1),width=float(width),
                 spacing=float(spacing.median()),length=float(length.median()),
                 normal_rms=float(normal.square().sum(2).mean().sqrt()),
                 fit_rms=float((normal-A@W).square().sum(2).mean().sqrt()))
    cutoff = u.norm(dim=2).amax(1)
    return dict(mean=mean,radius=radius,c=c,width=width,Q=Q,length=length,W=W,cutoff=cutoff),stats


class Surface(nn.Module):
    """One soft neighbourhood step, using only the point decoded from z."""
    def __init__(self,fit,quadratic,window='full'):
        super().__init__()
        if window not in ('full','scaled','trimmed'):
            raise ValueError('Unknown support window.')
        self.window = window
        self.quadratic = quadratic
        for k,v in fit.items():
            self.register_buffer(k,v)

    def forward(self,y):
        x = (y-self.mean)/self.radius
        c,Q = self.c,self.Q
        # Include a null update with the weight of an anchor four bandwidths away.
        dist2 = x.square().sum(1,keepdim=True)+c.square().sum(1)[None]-2*(x@c.T)
        logits = -.5*dist2/self.width.square()
        if self.window=='full':
            w = torch.cat((logits,logits.new_full((len(y),1),-8.)),1).softmax(1)[:,:-1]
        else:
            keep = (1.-dist2/self.cutoff.square()).clamp_min(0.).pow(3)
            mass = logits.exp()*keep
            w = mass/(.25+mass.sum(1,keepdim=True))
            if self.window=='scaled':
                # Same total weight and null component. Restore the original
                # relative weights, including extrapolations beyond the fit ball.
                w = w.sum(1,keepdim=True)*logits.softmax(1)
        # Never allocate the batch x anchors x ambient array.
        bases = Q.transpose(1,2).reshape(-1,x.size(1))
        q = (x@bases.T).unflatten(1,(len(c),Q.size(2)))-(c[:,:,None]*Q).sum(1)
        delta = w@c-w.sum(1,keepdim=True)*x+(w[:,:,None]*q).flatten(1)@bases
        if self.quadratic:
            A = features(q/self.length[None,:,None])
            delta = delta+(w[:,:,None]*A).flatten(1)@self.W.flatten(0,1)
        # Limit the physical displacement smoothly. The map is not certified injective.
        return y+self.radius*delta*torch.rsqrt(1.+delta.square().sum(1,keepdim=True)/.05**2)


class Shared(nn.Module):
    def __init__(self,base,layer):
        super().__init__()
        self.base,self.layer = base,layer

    def encode(self,x,t):
        return self.base.encode(x,t)

    def decode(self,h):
        return self.layer(self.base.decode(h))

    def forward(self,x,t):
        return self.base(x,t)


@torch.no_grad()
def compare(ref,x):
    d = ref.moe.experts[0].decoder[0].in_features
    fit_args,stats = fit(x,d)
    models = dict(base=ref)
    for key in ('plane','quadratic'):
        model = copy.deepcopy(ref)
        surface = Surface(fit_args,key=='quadratic').to(next(model.parameters()))
        model.autoencoder = Shared(model.autoencoder,surface)
        models[key] = model.eval().requires_grad_(False)
    return models,[stats]
