"""Fit monotone paths in gate and inverse parameter space using training corruptions."""
import copy

import numpy as np
import torch
from torch import nn


def solve(cost):
    """Minimize summed per-step risk. Each coefficient advances by at most one bin."""
    c = np.asarray(cost,dtype=float)
    if (c.ndim!=3 or not len(c) or c.shape[1]!=c.shape[2] or c.shape[1]<2
            or not np.isfinite(c).all()):
        raise ValueError('Expected finite [time, gate, inverse] costs.')
    n,m,_ = c.shape
    choices = [(0,0),(0,1),(1,0),(1,1)]
    prev = c[0]
    back = []
    for v in c[1:]:
        pad = np.pad(prev,((1,0),(1,0)),constant_values=np.inf)
        ways = np.stack([pad[1-a:m+1-a,1-b:m+1-b] for a,b in choices])
        back.append(ways.argmin(0))
        prev = v+ways.min(0)
    path = [(m-1,m-1)]
    for decision in reversed(back):
        i,j = path[-1]
        a,b = choices[decision[i,j]]
        path.append((i-a,j-b))
    return np.array(path[::-1])


def blend(before,after,gate,inverse):
    """Interpolate parameters inside one ordinary network. Preserve both endpoints exactly."""
    if not (0<=gate<=1 and 0<=inverse<=1):
        raise ValueError('Coefficients must lie in [0,1].')
    a,b = before.state_dict(),after.state_dict()
    if a.keys()!=b.keys():
        raise ValueError('Architectures differ.')
    state = {}
    for key,left in a.items():
        right = b[key]
        if key.startswith('moe.gate.'):
            w = gate
        elif key.startswith('moe.experts.') and '.decoder.' in key:
            w = inverse
        elif not torch.equal(left,right):
            raise ValueError('Shared weights or local coordinates changed at '+key)
        else:
            w = 0
        state[key] = left if w==0 else right if w==1 else torch.lerp(left,right,w)
    model = copy.deepcopy(before)
    model.load_state_dict(state)
    return model.eval().requires_grad_(False)


class Scheduled(nn.Module):
    """Dispatch the unchanged sampler at its actual time grid. Reuse models for equal bins."""
    def __init__(self,times,path,bank):
        super().__init__()
        if len(times)!=len(path) or not len(path) or len(set(times))!=len(path):
            raise ValueError('Expected a distinct sampling time for each row.')
        self.route = {float(t):bank[tuple(idx)] for t,idx in zip(times,path)}
        self.clean = self.route[float(times[-1])]

    @property
    def autoencoder(self):
        return self.clean.autoencoder

    @property
    def moe(self):
        return self.clean.moe

    def forward(self,x,t,hard=False):
        if t.shape!=(len(x),1) or (t.stride(0) and not torch.all(t==t[0])):
            raise ValueError('This evaluator expects one Euler time per batch.')
        return self.route[float(t[0,0])](x,t,hard=hard)


def grid_risk(weight,pred,x,t):
    """Axes are gate bin, decoder bin, batch, expert. Minimize the Phase 2 data term."""
    if (weight.ndim!=3 or pred.shape!=(*weight.shape,x.size(-1))
            or weight.size(1)!=len(x) or x.ndim!=2 or not 0<t<1):
        raise ValueError('Unpaired gate and expert observations.')
    err = (pred-x[None,:,None])/(1-t)
    v = torch.einsum('gbk,dbk->gd',weight,err.square().mean(-1))/len(x)
    # Observational diagnostic. Never used as a surrogate training objective.
    soft = torch.stack([(err*g[None,:,:,None]).sum(2).square().mean((1,2)) for g in weight])
    return torch.stack((v,soft),-1)


@torch.no_grad()
def risk(nets,x,times,seed,count):
    """Share identical training frames and noise across all times and candidates."""
    rng = torch.Generator(device=x.device).manual_seed(seed)
    rows = []
    for _ in range(count):
        sample = x[torch.randint(len(x),(1024,),device=x.device,generator=rng)]
        noise = torch.randn(sample.shape,device=x.device,generator=rng)
        block = []
        for t in times:
            h = nets[0].autoencoder.encode(t*sample+(1-t)*noise,sample.new_full((len(sample),1),t))
            weights,pred = [],[]
            for net in nets:
                f,g = net.moe.expert_outputs(h)
                y = net.autoencoder.decode(f.flatten(0,1)).unflatten(0,g.shape)
                weights.append(g)
                pred.append(y)
            block.append(grid_risk(torch.stack(weights),torch.stack(pred),sample,t))
        rows.append(torch.stack(block))
    return torch.stack(rows).double().mean(0).cpu().numpy()
