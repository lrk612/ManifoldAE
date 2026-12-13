"""Calibrate the cost of a failed encode-decode cycle from training observations."""
import copy

import torch
from torch import nn

from evidence import Evidence
from verify import encode


def tail_cost(cost,mode):
    # Both preserve the leading quadratic penalty close to a perfect cycle.
    if mode=='logcost':
        return 4*torch.log1p(cost/4)
    if mode=='capcost':
        return 9*cost/(9+cost)
    raise ValueError('Unknown tail penalty.')


@torch.no_grad()
def metric(net,x):
    """Fit delta h -> delta x in RMS-radius units with one map for all experts."""
    radius = (x-x.mean(0)).square().sum(1).mean().sqrt()
    h = encode(net,x)
    scale = (h-h.mean(0)).square().sum(1).mean().sqrt()
    a,b = [],[]
    for expert in net.moe.experts:
        y = net.autoencoder.decode(expert(h)[0])
        dh = (h-encode(net,y)).double()/scale
        dx = (x-y).double()/radius
        weight = (.05**2+dx.square().sum(1,keepdim=True)).rsqrt()
        a.append(dh*weight)
        b.append(dx*weight)
    f,r = torch.cat(a),torch.cat(b)
    lhs = f.T@f
    reg = 1.e-5*lhs.diagonal().mean()
    if not reg>0:
        raise ValueError('No informative cycles for calibration.')
    lhs.diagonal().add_(reg)
    return scale,torch.linalg.solve(lhs,f.T@r).to(x)


class CycleScore(nn.Module):
    def __init__(self,net,scale,transform,mode,sensitivity):
        super().__init__()
        if mode not in ('bounded','metric','margin','logcost','capcost'):
            raise ValueError('Unknown cycle score.')
        self.prior = net.moe.gate
        self.experts = net.moe.experts
        self.base = net.autoencoder
        self.register_buffer('scale',scale)
        self.register_buffer('transform',transform)
        self.register_buffer('sensitivity',sensitivity)
        self.mode = mode
        self.cut = 2.

    def logits(self,h,t,y):
        p = self.prior(h).softmax(1)
        back = self.base.encode((t[:,None]*y).flatten(0,1),t.expand_as(p).reshape(-1,1))
        a = (h[:,None]-back.unflatten(0,p.shape))/self.scale
        if self.mode!='bounded':
            a = a@self.transform
        # Same noise-dependent temperature for all scores.
        u = ((t-.01)*(32/.98)).clamp(0.,32.)
        left = u.long().clamp_max(31)
        gain = torch.lerp(self.sensitivity[left],self.sensitivity[left+1],u-left)
        weight = (.0125*self.scale)**2/((.0125*self.scale)**2+(.99-t).square()*gain)
        cost = a.square().sum(2)/.0125**2
        if self.mode=='margin':
            # A cut of 2 starts penalizing at half the 0.05 tolerance.
            cost = torch.relu((cost+1.e-12).sqrt()-self.cut).square()
        elif self.mode in ('logcost','capcost'):
            cost = tail_cost(cost,self.mode)
        return (p+.05*weight/p.size(1)).log()-weight*cost

    def forward(self,h):
        f = torch.stack([expert(h)[0] for expert in self.experts],1)
        y = self.base.decode(f.flatten(0,1)).unflatten(0,f.shape[:2])
        return self.logits(h,h.new_full((len(h),1),.99),y)


class Routed(nn.Module):
    def __init__(self,net,scale,transform,mode,sensitivity):
        super().__init__()
        self.autoencoder,self.moe = net.autoencoder,net.moe
        self.moe.gate = CycleScore(net,scale,transform,mode,sensitivity)

    def forward(self,x,t,hard=False):
        h = self.autoencoder.encode(x,t)
        f = torch.stack([e(h)[0] for e in self.moe.experts],1)
        y = self.autoencoder.decode(f.flatten(0,1)).unflatten(0,f.shape[:2])
        p = self.moe.gate.logits(h,t,y).softmax(1)
        if hard:
            p = nn.functional.one_hot(p.argmax(1),p.size(1)).to(y)
        return (p[:,:,None]*y).sum(1),p[:,:,None]


def variants(net,x,tails=False):
    scale,transform = metric(net,x)
    sensitivity = Evidence(net.autoencoder,x,1).sensitivity
    models = {'base':net}
    names = ('logcost','capcost') if tails else ('bounded','metric','margin')
    for name in names:
        m = Routed(copy.deepcopy(net),scale,transform,name,sensitivity)
        models[name] = m.eval().requires_grad_(False)
    return models
