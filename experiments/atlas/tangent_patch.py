"""A smooth shared encoder fitted on overlapping d-dimensional polynomial patches."""
from itertools import combinations_with_replacement
import math

import numpy as np
import torch
from torch import nn


def powers(d,degree):
    # Total degree, with constant and linear coefficients first.
    return [p for k in range(degree+1) for p in combinations_with_replacement(range(d),k)]


def chart_design(t,terms):
    return np.column_stack([t[:,q].prod(1) for q in terms])


def neighborhoods(h,count,size):
    # A greedy cover in the training landmark field. No test input or time labels.
    nearest = np.full(len(h),np.inf)
    center = np.linalg.norm(h-h.mean(0),axis=1).argmax()
    for _ in range(count):
        dist = ((h-h[center])**2).sum(1)
        ids = np.argpartition(dist,size-1)[:size]
        yield center,ids
        nearest = np.minimum(nearest,dist)
        center = nearest.argmax()


class TangentPatch(nn.Module):
    """Project onto every patch, then average its predicted feature, never its chart index."""
    def __init__(self,x,y,floor,d,degree):
        super().__init__()
        self.d,self.degree = d,degree
        self.register_buffer('curve',x.contiguous())
        self.register_buffer('field',y.contiguous())
        self.register_buffer('floor',floor)
        terms = powers(d,degree)
        if x.shape[:2]!=y.shape[:2] or len(terms)!=x.shape[1]:
            raise ValueError('Incompatible polynomial coefficients.')
        # Jacobian of the polynomial basis is a linear map on that basis.
        lower = x.new_zeros((len(terms),d,len(terms)))
        for k,q in enumerate(terms):
            for j in set(q):
                l = q.index(j)
                lower[terms.index(q[:l]+q[l+1:]),j,k] = q.count(j)
        self.register_buffer('lower',lower.flatten(1),persistent=False)
        self.terms = terms

    def basis(self,t):
        # Reuse smaller monomials, avoiding d**degree ordered products.
        a = [torch.ones_like(t[...,0])]
        for q in self.terms[1:]:
            a.append(a[self.terms.index(q[:-1])]*t[...,q[-1]])
        return torch.stack(a,-1)

    @staticmethod
    def clip(t):
        r = (t.square().sum(-1,keepdim=True)+1.e-24).sqrt()
        return t*torch.where(r<=.6,1.,(.6+.3*((r-.6)/.3).tanh())/r)

    def block(self,x,sigma):
        d = self.d
        # Stay in coefficient space. A [batch, patch, 64] residual is unnecessary.
        b = (x@self.curve.flatten(0,1).T).unflatten(1,self.curve.shape[:2])
        gram = self.curve@self.curve.transpose(1,2)
        t = b.new_zeros((*b.shape[:2],d))
        for _ in range(3):
            phi = self.basis(t)
            jac = (phi@self.lower).unflatten(-1,(d,-1))
            jg = torch.einsum('npdi,pij->npdj',jac,gram)
            g = (jg@jac.transpose(-1,-2))
            rhs = jac@b.unsqueeze(-1)-jg@phi.unsqueeze(-1)
            # A small damping remains positive even in an almost singular patch.
            g = g+torch.eye(d,device=x.device,dtype=x.dtype)*1.e-14
            if d==1:
                step = rhs[...,0]/g[...,0]
            elif d==2:
                a,c,v = g[...,0,0],g[...,1,1],g[...,0,1]
                l,r = rhs[...,0,0],rhs[...,1,0]
                step = torch.stack((c*l-v*r,a*r-v*l),-1)/(a*c-v.square()).clamp_min(1.e-28)[...,None]
            else:
                step = torch.linalg.solve(g,rhs).squeeze(-1)
            t = self.clip(t+step)
        phi = self.basis(t)
        q = torch.einsum('npi,pij->npj',phi,gram)
        dist = x.square().sum(1,keepdim=True)+(phi*(q-2*b)).sum(-1)
        rate = dist/(sigma.square()+self.floor.square())+t.square().sum(-1)/.35**2
        w = (-.5*rate).softmax(1)
        return (phi*w[...,None]).flatten(1)@self.field.flatten(0,1)

    def forward(self,x,sigma):
        if sigma.shape==(1,1):
            sigma = sigma.expand(len(x),1)
        if sigma.shape!=(len(x),1):
            raise ValueError('Expected one noise scale per point.')
        n = max(8,min(512,2500000//(self.curve.shape[0]*self.curve.shape[1]*self.d)))
        return torch.cat([self.block(b,s) for b,s in zip(x.split(n),sigma.split(n))])


class OrthogonalPatch(TangentPatch):
    """Use a fixed observation-space tangent frame instead of repeated inversion."""
    def __init__(self,x,y,floor,d,degree,frame,offset):
        super().__init__(x,y,floor,d,degree)
        self.register_buffer('frame',frame)
        self.register_buffer('offset',offset)

    def block(self,x,sigma):
        u = (x@self.frame.flatten(0,1).T).unflatten(1,self.frame.shape[:2])-self.offset
        phi = self.basis(self.clip(u))
        b = (x@self.curve.flatten(0,1).T).unflatten(1,self.curve.shape[:2])
        gram = self.curve@self.curve.transpose(1,2)
        q = torch.einsum('npi,pij->npj',phi,gram)
        dist = x.square().sum(1,keepdim=True)+(phi*(q-2*b)).sum(-1)
        rate = dist/(sigma.square()+self.floor.square())+u.square().sum(-1)/.35**2
        w = (-.5*rate).softmax(1)
        return (phi*w[...,None]).flatten(1)@self.field.flatten(0,1)


@torch.no_grad()
def fit_patches(x,h,d,degree=4,count=256,field='landmark',orthogonal=False):
    if x.ndim!=2 or h.ndim!=2 or len(x)!=len(h) or not 0<d<=min(x.size(1),h.size(1)):
        raise ValueError('Expected aligned matrices and a positive intrinsic dimension.')
    terms = powers(d,degree)
    if degree<1 or not 1<=count<=len(x) or len(x)<2*len(terms):
        raise ValueError('Insufficient training points for the polynomial fit.')
    if field not in ('landmark','ambient'):
        raise ValueError('Unknown feature field.')
    a,y = [v.detach().cpu().double().numpy() for v in (x,h)]
    size = min(len(x),max(16,2*len(terms),math.ceil(2.5*len(x)/count)))
    coefficients,residual,frames,offsets = [],[],[],[]
    source = a if orthogonal else y
    for c,idx in neighborhoods(y,count,size):
        v = source[idx]
        # Local PCA defines a frame only for regression, not the MoE coordinates.
        basis = np.linalg.svd(v-v.mean(0),full_matrices=False)[2][:d].T
        t = (v-source[c])@basis
        scale = np.linalg.norm(t,axis=1).max()
        if not scale>1.e-12:
            raise ValueError('Degenerate neighborhood.')
        if orthogonal:
            frames.append(.82*basis.T/scale)
            offsets.append(frames[-1]@a[c])
        design = chart_design(.82*t/scale,terms)
        target = y[idx] if field=='landmark' else a[idx]*math.sqrt(a.shape[1])
        beta = np.linalg.pinv(design,rcond=1.e-6)@np.column_stack([a[idx],target])
        residual.extend(np.linalg.norm(a[idx]-design@beta[:,:a.shape[1]],axis=1))
        coefficients.append(beta)
    floor = max(.5*.025**2,float(np.median(residual)))
    b = torch.as_tensor(np.stack(coefficients),device=x.device)
    if orthogonal:
        frame,offset = (torch.as_tensor(np.stack(v),device=x.device) for v in (frames,offsets))
        return OrthogonalPatch(b[:,:,:a.shape[1]],b[:,:,a.shape[1]:],b.new_tensor(floor),
                               d,degree,frame,offset)
    return TangentPatch(b[:,:,:a.shape[1]],b[:,:,a.shape[1]:],b.new_tensor(floor),d,degree)


def restore(state,d,degree):
    if 'frame' in state:
        return OrthogonalPatch(state['curve'],state['field'],state['floor'],d,degree,
                               state['frame'],state['offset'])
    return TangentPatch(state['curve'],state['field'],state['floor'],d,degree)
