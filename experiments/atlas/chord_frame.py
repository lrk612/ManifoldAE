"""Smooth the coordinate proposal using decoder chords at the training neighborhood scale."""
import copy
import math

import torch

from chart_step import select,step
from observed_step import Coordinate
from verify import encode


def directions(z):
    """Symmetric whitening and one chart-wide spacing. No neighbor lookups at inference."""
    n,d = z.shape
    if n<=d+1:
        raise ValueError('Cannot estimate chart spacing.')
    v = z.double()-z.double().mean(0)
    eig,Q = torch.linalg.eigh(v.T@v/n)
    if not torch.isfinite(eig).all() or eig[0]<=1.e-10*eig[-1]:
        raise ValueError('Singular training chart.')
    scale = eig.sqrt()
    S = (Q*scale)@Q.T
    u = v@((Q/scale)@Q.T)
    # Exclude the center itself.
    dist = torch.cat([torch.cdist(part,u,compute_mode='donot_use_mm_for_euclid_dist')
                      .topk(d+2,largest=False).values[:,-1] for part in u.split(512)])
    h = dist.median()
    if not 0.<h<math.inf:
        raise ValueError('Unresolved chart spacing.')
    return S*h,float(h)


class ChordCoordinate(Coordinate):
    def __init__(self,original,L):
        torch.nn.Module.__init__(self)
        self.initial,self.branch,self.shared = original.initial,original.branch,original.shared
        self.D,self.strength = original.D,original.strength
        self.register_buffer('radius',original.radius)
        self.register_buffer('variance',original.variance)
        ref = original.radius
        self.register_buffer('chords',L.T.to(ref))
        self.register_buffer('inverse',torch.linalg.inv(L).to(ref))

    def frame(self,z):
        dtype = z.dtype
        z = z.to(self.chords)
        v = z[:,None]+self.chords
        w = z[:,None]-self.chords
        sites = torch.cat([z[:,None],v,w],1)
        y = self.shared(self.branch(sites.flatten(0,1))).unflatten(0,sites.shape[:2])
        hi,lo = y[:,1:].chunk(2,1)
        B = (.5*(hi-lo)).mT@self.inverse
        return y[:,0].to(dtype),B.to(dtype)

    def proposal(self,h,t=None):
        z = self.initial(h[:,:-self.D-1].contiguous())
        y,B = self.frame(z)
        return z,step(B,h[:,-self.D-1:-1]-y,self.radius)


@torch.no_grad()
def adapt(raw,x,factor=1.):
    if not 0.<factor<math.inf:
        raise ValueError('Expected a positive chord scale.')
    net = copy.deepcopy(raw)
    h = encode(net,x)
    logits = net.moe.gate(h)
    use = logits.amax(1,keepdim=True)-logits<.5
    spacings = []
    for k,e in enumerate(net.moe.experts):
        z = e.encoder.initial(h[use[:,k],:-x.size(1)-1].contiguous())
        basis,width = directions(z)
        e.encoder = ChordCoordinate(e.encoder,factor*basis)
        spacings.append(factor*width)
    records = select(net,x)
    for k,(e,row) in enumerate(zip(net.moe.experts,records)):
        e.encoder.strength = row['alpha']
        row.update(spacing=spacings[k])
    return net.eval(),records


def precise_frame(net):
    """Only change proposal arithmetic after fitting. Keep the actual inverse and code in fp32."""
    memo = {}
    for expert in net.moe.experts:
        frame = expert.encoder
        # The frozen proposal shares modules with the actual inverse. Detach before casting.
        frame.branch = copy.deepcopy(frame.branch,memo).double()
        frame.shared = copy.deepcopy(frame.shared,memo).double()
        frame.chords = frame.chords.double()
        frame.inverse = frame.inverse.double()
