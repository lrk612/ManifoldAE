"""Learn a collar on unordered training observations, keeping all coordinate maps fixed."""
from copy import deepcopy
from math import sqrt

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from cross_derivative import local
from echo_gate import fit
from echo_time import dispatch
from optimization import optimize
from sector_split_eval import band


def graph(x,neighbors=40):
    """Shortest paths cannot jump between disconnected point-cloud components."""
    points = x.detach().cpu().numpy()
    dist,idx = cKDTree(points).query(points,k=min(len(x),neighbors+1))
    row = np.broadcast_to(np.arange(len(points))[:,None],idx.shape)
    mask = row!=idx
    a = csr_matrix((np.maximum(dist[mask],1.e-12),(row[mask],idx[mask])),shape=(len(x),len(x)))
    return a.maximum(a.T)


def collar(x,scores,adj,fraction=.25):
    # A width in units of the chart's within-owner RMS pair distance. No test cadence.
    owner = scores.argmax(1)
    mask = band(scores)
    for k in range(scores.shape[1]):
        ids = torch.where(owner==k)[0]
        if len(ids)<2:
            continue
        p = x[ids]
        radius = (2*(p-p.mean(0)).square().sum(1).mean()).sqrt()
        dist = dijkstra(adj,indices=ids.cpu().numpy().astype(np.int32),min_only=True)
        mask[:,k] |= torch.from_numpy(dist<=float(radius)*fraction).to(x.device)
    return mask


def calibrate(scores,valid,target):
    """Fit one positive inverse temperature. The old winner is invariant.

    Aim for a .4 gap on the 90th percentile of eligible runner-ups. No failed
    training pair outside the old .5 band may be introduced by this change.
    """
    gap = scores.amax(1,keepdim=True)-scores
    positive = target&valid&(gap>0)
    excluded = (~valid)&(gap>=.5)
    alpha = 1.
    if positive.any():
        alpha = min(1.,.4/max(float(torch.quantile(gap[positive].double(),.9)),1.e-12))
    if excluded.any():
        alpha = min(1.,max(alpha,.50001/float(gap[excluded].min())))
    changed = scores*alpha
    if ((band(changed)&~band(scores)&~valid).any() or
            not torch.equal(scores.argmax(1),changed.argmax(1))):
        raise ArithmeticError('Training gate invariant failed')
    return alpha


def predict(net,x,w):
    t = x.new_full((len(x),1),.99)
    h = net.autoencoder.encode(.99*x,t)
    f = torch.stack([m(h)[0] for m in net.moe.experts],1)
    y = net.autoencoder.decode(f.flatten(0,1)).reshape_as(f)
    return dispatch(net,h,t,y,w),y


@torch.no_grad()
def adapt(original,x,support,seed,steps=3000,batch=256):
    """Equal update budgets. Only each expert's latent-to-hidden decoder learns."""
    net = deepcopy(original).requires_grad_(False)
    base = net.autoencoder
    h = base.encode(.99*x,x.new_full((len(x),1),.99))
    z = torch.stack([m.encoder(h) for m in net.moe.experts],1)
    dec = torch.nn.ModuleList([m.decoder for m in net.moe.experts])
    ix,k = support.nonzero().T
    if len(ix)<len(x) or not support.any(1).all():
        raise ValueError('Training support is incomplete')
    lr = .00015
    opt = torch.optim.Adam(dec.requires_grad_(True).parameters(),lr=x.new_tensor(lr),
                           fused=x.is_cuda,capturable=x.is_cuda)
    torch.manual_seed(seed)
    def step():
        opt.zero_grad(set_to_none=True)
        pick = torch.randint(len(ix),(batch,),device=x.device)
        i,u = ix[pick],k[pick]
        pred = base.decode(local(dec,u,z[i,u,None,:])[:,0])
        loss = (pred-x[i]).square().mean()
        loss.backward()
        opt.step()
        return loss.detach().view(1)

    with torch.enable_grad():
        optimize(step,opt,[lr],steps,'collar',floor=.01)
    return net.requires_grad_(False)


@torch.no_grad()
def risk_fit(net,x):
    return fit(deepcopy(net).double().cpu(),x.double().cpu())[0].to(x)


def residual(raw,p):
    """Per-field RMS outside the linear training span, computed in bounded blocks."""
    return torch.cat([(v-v@p@p.T).square().mean(1).sqrt() for v in raw.split(128)])


def error(y,x,extra):
    return torch.hypot((y-x[:,None]).square().mean(-1).sqrt(),extra[:,None])
