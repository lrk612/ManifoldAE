"""Winding of the difference of two sampled, piecewise-linear planar curves."""
import math

import torch


def _boundary(z):
    if z.ndim!=4 or z.size(1)!=2 or z.size(2)<2 or z.size(3)!=2 or z.dtype!=torch.double:
        raise ValueError('Expected double coordinates [N,2,m,2] with m >= 2.')
    a,b = z.unbind(1)
    # Counterclockwise around the parameter rectangle (s,t), each corner once.
    return torch.cat((a[:,:-1]-b[:,:1],a[:,-1:]-b[:,:-1],
                      a[:,1:].flip(1)-b[:,-1:],a[:,:1]-b[:,1:].flip(1)),1)


def _measure(boundary):
    finite = torch.isfinite(boundary).all((1,2))
    scale = boundary.abs().amax((1,2)).clamp_min(1.)
    p = boundary/scale[:,None,None]
    q = p.roll(-1,1)
    # Distance to the closed segments, including repeated vertices.
    v = q-p
    length2 = v.square().sum(2)
    t = -(p*v).sum(2)/torch.where(length2>0,length2,1.)
    gap = (p+t.clamp(0.,1.)[:,:,None]*v).norm(dim=2).amin(1)
    radius = gap*scale
    cross = p[:,:,0]*q[:,:,1]-p[:,:,1]*q[:,:,0]
    turns = torch.atan2(cross,(p*q).sum(2)).sum(1)/(2.*math.pi)
    winding = turns.round()
    valid = finite & torch.isfinite(radius) & (gap>1.e-12) & ((turns-winding).abs()<1.e-7)
    return dict(degree=torch.where(valid,winding,0.).long(),valid=valid,radius=radius)


@torch.no_grad()
def measure(z,ref=None):
    """Measure the winding of F(s,t) = a(s)-b(t) on the parameter boundary.

    Only use degree where valid. Nonzero degree forces an intersection of the
    polylines. Zero allows cancellations. For equal sampling grids the largest
    boundary-node displacement bounds the continuous boundary displacement.
    Stability concerns these polygons only, not the encoder between samples.
    """
    boundary = _boundary(z)
    result = _measure(boundary)
    if ref is not None:
        if z.shape!=ref.shape or z.device!=ref.device:
            raise ValueError('Reference must use the same grid and device.')
        before = _boundary(ref)
        base = _measure(before)
        drift = (boundary-before).norm(dim=2).amax(1)
        result['stable'] = (result['valid'] & base['valid'] & (drift<base['radius'])
                            & (result['degree']==base['degree']))
    return result
