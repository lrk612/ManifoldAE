"""A data-fitted implicit constraint in the affine span of the training cloud."""
from itertools import combinations_with_replacement
from math import comb

import torch
from torch import nn


def basis(r,degree):
    return [v for k in range(1+degree) for v in combinations_with_replacement(range(r),k)]


def indices(terms,r,degree):
    # Append a unit coordinate to pad terms with unequal degrees.
    return torch.tensor([list(t)+[r]*(degree-len(t)) for t in terms],dtype=torch.long)


def powers(x,idx):
    v = torch.cat((x,torch.ones_like(x[:,:1])),1)
    return v[:,idx].prod(-1)


def coefficients(terms,r,a):
    ids = {k:i for i,k in enumerate(terms)}
    grad = a.new_zeros(len(terms),a.size(1),r)
    for i,k in enumerate(terms):
        for j,v in enumerate(k):
            grad[ids[k[:j]+k[j+1:]],:,v] += a[i]
    return torch.cat((a,grad.flatten(1)),1)


class Level(nn.Module):
    def __init__(self,center,axes,idx,coef):
        super().__init__()
        self.register_buffer('center',center)
        self.register_buffer('axes',axes)
        self.register_buffer('idx',idx)
        self.register_buffer('coef',coef)
        self.floor = 1.e-12

    def values(self,u):
        r = u.size(1)
        a = powers(u,self.idx)@self.coef
        m = a.size(1)//(r+1)
        return a[:,:m],a[:,m:].unflatten(1,(m,r))

    def forward(self,x,steps=3):
        v = (x.to(self.axes)-self.center)@self.axes
        eye = torch.eye(v.size(1),device=v.device,dtype=v.dtype)
        for _ in range(steps):
            f,j = self.values(v)
            if f.size(1)==1:
                g = j[:,0]
                v = v-g*f/(1.001*g.square().sum(1,keepdim=True)+self.floor)
                continue
            gram = j.mT@j
            ridge = .001*gram.diagonal(dim1=1,dim2=2).sum(1)+self.floor
            delta = torch.linalg.solve_ex(gram+ridge[:,None,None]*eye,j.mT@f.unsqueeze(2))[0]
            v = v-delta.squeeze(2)
        return (self.center+v@self.axes.T).to(x)


@torch.no_grad()
def fit(x,d,max_degree=6,damping=0.):
    """Choose the lowest order with enough independent gradients and small residuals."""
    x = x.detach().cpu().double()
    mean = x.mean(0)
    _,s,vt = torch.linalg.svd(x-mean,full_matrices=False)
    r = int((s>s[0]*1.e-6).sum())
    record = dict(rank=r,n=len(x),d=d,degree=0,equations=0)
    if r<=d:
        return None,record
    axes = vt[:r].T.contiguous()
    u = (x-mean)@axes
    for degree in range(2,max_degree+1):
        if comb(r+degree,degree)>min(512,len(x)//5):
            break
        terms = basis(r,degree)
        idx = indices(terms,r,degree)
        m = powers(u,idx)
        scale = m.square().mean(0).sqrt().clamp_min(1.e-12)
        _,sing,vh = torch.linalg.svd(m/scale,full_matrices=False)
        keep = sing<(1.e-7*sing[0])
        if int(keep.sum())<r-d:
            continue
        a = vh[keep].T/scale[:,None]
        a = a/a.norm(dim=0)
        candidate = Level(mean,axes,idx,coefficients(terms,r,a))
        f,j = candidate.values(u)
        sv = torch.linalg.svdvals(j)
        normal = sv[:,r-d-1]/sv[:,0].clamp_min(1.e-14)
        tangent = (sv[:,r-d]/sv[:,0].clamp_min(1.e-14) if sv.size(1)>r-d
                   else torch.zeros_like(normal))
        if normal.min()<1.e-3 or tangent.max()>1.e-3:
            continue
        candidate.floor += (damping*float(sv[:,r-d-1].median()))**2
        movement = (candidate(x)-x).norm(dim=1).max()
        if movement>1.e-5:
            continue
        record.update(degree=degree,equations=int(keep.sum()),rank_ratio=float(normal.min()),
                      leakage=float(tangent.max()),train_move=float(movement),residual=float(f.abs().max()),
                      floor=candidate.floor)
        return candidate,record
    return None,record
