"""Revisit active readout constraints with a correction vector per Euclidean ball."""
import copy

import numpy as np
import torch

from project_last import design,violations


class Balls:
    """Dykstra corrections lie along M^-1 h, so only one output vector is stored per cut."""
    def __init__(self,inv):
        self.inv = inv
        self.cuts = {}

    def add(self,h,y,r):
        key = h.tobytes(),y.tobytes(),float(r)
        if key in self.cuts:
            return
        d = self.inv@h
        norm2 = h@d
        if r<=0 or not np.isfinite(norm2) or norm2<=0:
            raise ValueError('Invalid readout ball.')
        self.cuts[key] = h,y,r,d/norm2,np.zeros_like(y)

    def sweep(self,w):
        change = 0.
        for h,y,r,p,u in self.cuts.values():
            e = h@w-y+u
            t = np.linalg.norm(e)
            v = e*(1.-r/t) if t>r else np.zeros_like(e)
            delta = u-v
            change = max(change,np.linalg.norm(delta)/r)
            w += p[:,None]*delta
            u[:] = v
        return change


@torch.no_grad()
def correct(net,x,ts):
    """Fit the same finite training constraints and metric as the ordinary projection."""
    cpu = copy.deepcopy(net).cpu().double()
    x = x.cpu().double()
    blocks,inv = design(cpu,x,ts,False)
    radius = float((x-x.mean(0)).square().sum(1).mean().sqrt())
    layer = cpu.autoencoder.decoder[-1]
    start = np.vstack((layer.weight.numpy().T,layer.bias.numpy()))
    w = start.copy()
    pool = Balls(inv)
    steps = 0
    for outer in range(21):
        bad,err,rho = violations(blocks,w,radius)
        if not bad or outer==20:
            break
        for h,y,r in bad:
            pool.add(h,y,r)
        for _ in range(96):
            steps += 1
            if pool.sweep(w)<1.e-7:
                break
    if not np.isfinite(w).all():
        raise ArithmeticError('Nonfinite projected weights.')
    if not bad:
        layer = net.autoencoder.decoder[-1]
        layer.weight.copy_(torch.from_numpy(w[:-1].T))
        layer.bias.copy_(torch.from_numpy(w[-1]))
    return dict(sweeps=steps,cuts=len(pool.cuts),remaining=len(bad),error=err,rho=rho,
                trial=float(np.linalg.norm(w-start)/np.linalg.norm(start)))
