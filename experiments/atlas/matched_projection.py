"""Fit the chart coordinates to the decoder actually used at inference."""
import copy

import torch
from torch import nn

import bounded_shift
from bounded_study import mesh,trajectories
from chart_step import decode_frame,step
import direction_mesh
import return_tracks


def push(shift,y,T):
    """Return F(y) and DF(y) T, using only d columns and no D by D Jacobian."""
    if not len(shift.c):
        return y,T
    p = (y-shift.origin)/shift.width
    q = p[:,None]-shift.c
    A = (-.5*q.square().sum(2)).exp()
    dA = -(A[:,:,None]/shift.width)*(q@T)
    return y+A@shift.coeff,T+(dA.mT@shift.coeff).mT


class Project(nn.Module):
    """One more regularized least squares step from the frozen base coordinate."""
    def __init__(self,coordinate,shift=None):
        super().__init__()
        self.coordinate,self.shift = coordinate,shift

    def forward(self,h,t=None):
        orig = self.coordinate
        z = orig(h)
        y,T = decode_frame(orig.branch,orig.shared,z)
        if self.shift is not None:
            y,T = push(self.shift,y,T)
        r = h[:,-orig.D-1:-1]-y
        t = h[:,-1:]
        ratio = ((1.-t)/t).square()
        weight = (orig.variance+(.01/.99)**2)/(orig.variance+ratio).clamp_min(1.e-12)
        return z+weight.clamp_max(1.)*step(T,r,orig.radius)


def wrap(net):
    model = copy.deepcopy(net)
    for e in model.moe.experts:
        layer = e.decoder.shift if isinstance(e.decoder,bounded_shift.Field) else None
        e.encoder = Project(e.encoder,layer)
    return model.eval().requires_grad_(False)


def compare(models,records):
    # The unmodified field control is evaluated separately with exactly the same data.
    return dict(base=models['base'],second=wrap(models['base']),matched=wrap(models['field']),
                aligned=wrap(models['margin'])),records


def run(cfg,models,x):
    return compare(*trajectories(cfg,models,x))


def analytic(net,x):
    return compare(*mesh(net,x))


if __name__=='__main__':
    import sys
    mode = sys.argv.pop(1)
    if mode=='tracks':
        return_tracks.main(run)
    elif mode=='mesh':
        direction_mesh.main(analytic)
    else:
        raise ValueError('Expected mesh or tracks.')
