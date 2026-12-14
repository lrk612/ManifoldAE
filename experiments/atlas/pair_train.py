"""Compare orientation-free and oriented secants on the same graph and the same MoE."""
import torch
from torch.nn import functional as F

from pilot import smooth
from core.model import MoE_AE
from learn import experts
from optimization import optimize
from pair_pool import whitening


MODES = ('none','distance','direction','point')


def secant_loss(z,r,w,mode):
    """The first half contains anchors. The second contains paired samples."""
    if mode=='none':
        return z.new_zeros(())
    if mode=='point':
        return ((z-r).square().sum(-1)*w).sum()/w.sum().clamp_min(1)
    a,b = z.chunk(2)
    u,v = r.chunk(2)
    overlap = torch.minimum(*w.chunk(2))
    target = (u-v).norm(dim=-1)
    if mode=='distance':
        distance = (a-b).norm(dim=-1)
    elif mode=='direction':
        distance = ((a-b)*F.normalize(u-v,dim=-1)).sum(-1)
    else:
        raise ValueError(mode)
    # Cap the influence of extremely short or nearly coincident reference pairs.
    violation = (.5*target-distance).relu().square()/(.05**2+target.square())
    return (violation*overlap).sum()/overlap.sum().clamp_min(1)


def transform(pool,source):
    if source=='hidden':
        center = pool.h.mean(0)
        mat = whitening(pool.h)
        h = (pool.h-center)@mat
    elif source=='input':
        center,mat = pool.a.mean(0),pool.axes0
        h = (pool.a-center)@mat
    else:
        raise ValueError(source)
    scale = h.square().mean().sqrt()
    return center,mat/scale,h/scale


def train(pool,h,mode,steps,seed):
    """The graph and initial network stay fixed between objectives."""
    torch.manual_seed(seed)
    moe = smooth(MoE_AE(64,pool.d,pool.K),6.).to(h.device)
    opt = torch.optim.Adam(moe.parameters(),lr=h.new_tensor(.002),fused=True,capturable=h.is_cuda)
    target = pool.scores.softmax(1)
    b = 128
    # Sample a second point from the first point's assigned graph chart.
    owner = pool.scores.argmax(1)
    cdf = pool.weight.T.cumsum(1).contiguous()
    cdf = cdf/cdf[:,-1:]
    def step():
        opt.zero_grad(set_to_none=True)
        i = torch.randint(len(h),(b,),device=h.device)
        local = pool.nbr[i[:b//2],torch.randint(pool.degree,(b//2,),device=h.device)]
        rand = torch.rand(b//2,1,device=h.device)
        distant = torch.searchsorted(cdf[owner[i[b//2:]]],rand,right=True).squeeze(1).clamp_max(len(h)-1)
        idx = torch.cat([i,local,distant])
        scores = moe.gate(h[idx])
        rec,z = experts(moe,h[idx])
        w = pool.weight[idx]
        # Each expert predicts the same normalized, projected observation.
        clean = ((rec-8*pool.a[idx,None]).square().mean(2)*w).sum(1).mean()
        route = -(target[idx]*scores.log_softmax(1)).sum(1).mean()
        # Penalize scale drift so expansion alone cannot solve the separation loss.
        mass = w.sum(0).clamp_min(1)
        mean = (z*w[:,:,None]).sum(0)/mass[:,None]
        var = ((z-mean).square().sum(2)*w).sum(0)/mass
        norm = (mean.square().sum(1)+(var-1).square()).mean()
        pair = secant_loss(z,pool.ref[idx],w,mode)
        loss = clean+.1*route+.01*norm+pair
        loss.backward()
        opt.step()
        return torch.stack([clean,route,norm,pair]).detach()
    optimize(step,opt,[.002],steps,mode,floor=.01,every=1000)
    return moe.eval().requires_grad_(False)
