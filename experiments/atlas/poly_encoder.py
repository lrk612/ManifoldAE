"""Compact chart-independent projection onto overlapping quartic curves."""
import numpy as np
import torch
from torch import nn


def _chain(x,count):
    s = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(x,axis=0),axis=1))]
    if (np.diff(s)<=0).any():
        raise ValueError('Repeated points on an ordered edge.')
    s *= count/s[-1]
    for center in np.arange(count)+.5:
        t = s-center
        ids = np.flatnonzero(abs(t)<.85)
        if len(ids)<7:
            ids = np.argsort(abs(t))[:7]
        yield ids,t[ids]


def _cloud(x,h,count):
    # Cover the teacher's embedding, then parameterize each neighborhood by
    # its leading observation-space tangent. Its sign is arbitrary.
    k = min(len(x),max(16,int(np.ceil(3*len(x)/count))))
    nearest = np.full(len(x),np.inf)
    center = np.argmax(np.linalg.norm(h-h.mean(0),axis=1))
    for _ in range(count):
        d = np.sum((h-h[center])**2,axis=1)
        ids = np.argpartition(d,k-1)[:k]
        a = x[ids]
        v = np.linalg.svd(a-a.mean(0),full_matrices=False)[2][0]
        t = (a-x[center])@v
        scale = abs(t).max()
        if scale<1.e-12:
            raise ValueError('Degenerate local curve.')
        yield ids,.85*t/scale
        nearest = np.minimum(nearest,d)
        center = nearest.argmax()


class PolyEncoder(nn.Module):
    def __init__(self,curve,field,floor):
        super().__init__()
        self.register_buffer('curve',curve.contiguous())
        self.register_buffer('field',field.contiguous())
        self.register_buffer('floor',floor)

    @staticmethod
    def _clip(t):
        # Identity on the central cell, smooth saturation in the overlap.
        u = (t.abs()-.55)/.28
        return torch.where(u<=0,t,t.sign()*(.55+.28*u.tanh()))

    def forward(self,x,sigma):
        # Use float64 coefficients to resolve nearby turns. Batched dot
        # products avoid materializing the [batch, patches, channels] cloud.
        a = (x@self.curve.flatten(0,1).T).unflatten(1,(-1,5))
        g = self.curve@self.curve.transpose(1,2)
        t = self._clip((a[:,:,1]-g[:,0,1])/g[:,1,1].clamp_min(1.e-15))
        one,zero = torch.ones_like(t),torch.zeros_like(t)
        for i in range(3):
            q = t.square()
            phi = torch.stack((one,t,q,q*t,q.square()),2)
            b = torch.einsum('nmi,mij->nmj',phi,g)
            if i<2:
                # Two Gauss-Newton steps from the central tangent.
                v = torch.stack((zero,one,2*t,3*q,4*q*t),2)
                speed2 = (v*torch.einsum('nmi,mij->nmj',v,g)).sum(2)
                t = self._clip(t+(v*(a-b)).sum(2)/speed2.clamp_min(1.e-15))
        d2 = x.square().sum(1,keepdim=True)+(phi*(b-2*a)).sum(2)
        rate = d2/(sigma.square()+self.floor.square())+(t/.35).square()
        weights = (-.5*rate).softmax(1)
        return (phi*weights[:,:,None]).flatten(1)@self.field.flatten(0,1)


@torch.no_grad()
def fit_encoder(x,h,chain,count=256):
    """Fit shared observation and landmark polynomials, retaining no samples."""
    if x.ndim!=2 or h.ndim!=2 or len(x)!=len(h) or len(x)<7 or count<1:
        raise ValueError('Expected paired training matrices and a positive patch count.')
    a,y = x.detach().double().cpu().numpy(),h.detach().double().cpu().numpy()
    neighborhoods = _chain(a,count) if chain else _cloud(a,y,count)
    coefs,residual = [],[]
    for ids,t in neighborhoods:
        design = np.vander(t,5,increasing=True)
        b = np.linalg.pinv(design)@np.column_stack((a[ids],y[ids]))
        coefs.append(b)
        residual.append(np.linalg.norm(a[ids]-design@b[:,:a.shape[1]],axis=1))
    # Keep the original clean normal bandwidth on smooth curves, widening
    # only for unresolved transverse variation in the training data.
    floor = max(.5*.025**2,float(np.median(np.concatenate(residual))))
    b = torch.as_tensor(np.stack(coefs),device=x.device)
    return PolyEncoder(b[:,:,:a.shape[1]],b[:,:,a.shape[1]:],b.new_tensor(floor))


def restore_encoder(state):
    return PolyEncoder(state['curve'],state['field'],state['floor'])
