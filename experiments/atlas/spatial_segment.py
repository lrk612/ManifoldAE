"""Float64 enclosures of the full inverse correction segment, without directed rounding."""
import math

import torch
from torch import nn
from torch.nn.functional import linear

from connected_fit import inputs
from pilot import OUT
from report import table
from scale_eval import options,tests
from scale_fit import build
from spatial_audit import outputs
from spatial_fit import margins
from verify import encode


def activation(layer,c,v,r):
    """For t in [-1,1], propagate c + t v + [-r,r] through a convex activation."""
    width = v.abs()+r
    if isinstance(layer,nn.ReLU):
        fun = torch.relu
        slope = (c>0).to(c)
        eps = 0.
    elif isinstance(layer,nn.Softplus) and layer.beta>0:
        def fun(z):
            return torch.logaddexp(torch.zeros_like(z),layer.beta*z)/layer.beta
        slope = torch.sigmoid(layer.beta*c)
        # Uniform error of the thresholded implementation relative to smooth Softplus.
        eps = math.exp(-layer.threshold)/layer.beta
    else:
        raise TypeError('Unsupported activation for a convex enclosure.')
    y = fun(c)
    # The tangent remainder is nonnegative and its maximum is at an endpoint.
    d = torch.maximum(fun(c+width)-y-width*slope,fun(c-width)-y+width*slope).clamp_min(0.)/2
    return y+d,v*slope,r*slope+d+eps


def lower_bound(net,center,half,target):
    """Lower bound on max_j logits_j - logits_target - .5 over an entire segment."""
    base = net.autoencoder
    gate = net.moe.gate
    time = base.time_embed(center.new_full((len(center),1),.99))
    c = torch.cat((.99*center,time),1)
    v = torch.cat((.99*half,torch.zeros_like(time)),1)
    r = torch.zeros_like(c)
    for layer in (*base.encoder,*gate.query_net):
        if isinstance(layer,nn.Linear):
            c,v,r = layer(c),linear(v,layer.weight),linear(r,layer.weight.abs())
        else:
            c,v,r = activation(layer,c,v,r)
    keys = gate.expert_embeddings
    W = gate.scale*(keys[None]-keys[target,None])
    lo = (W*c[:,None]).sum(2)-(W*v[:,None]).sum(2).abs()-(W.abs()*r[:,None]).sum(2)
    return lo.amax(1)-.5


def certify(net,a,b,target,depth=15,tol=1.e-9):
    """Return segment-wise leaves, positive lower bound and any interior witness."""
    n = len(a)
    ids = torch.arange(n,device=a.device)
    lo,hi = a.new_zeros(n),a.new_ones(n)
    bound = a.new_full((n,),torch.inf)
    leaves,level = torch.zeros_like(ids),torch.zeros_like(ids)
    witness = a.new_full((n,),-1.)
    unresolved = torch.zeros_like(ids)
    for step in range(depth+1):
        if not len(ids):
            break
        mid = (lo+hi)/2
        move = b[ids]-a[ids]
        y = a[ids]+mid[:,None]*move
        half = (.5*(hi-lo))[:,None]*move
        gap = -margins(net,encode(net,y)).gather(1,target[ids,None]).flatten()
        low = lower_bound(net,y,half,target[ids])
        if not torch.isfinite(low+gap).all() or (low>gap+tol).any():
            raise ArithmeticError('Invalid gate enclosure.')
        level[ids.unique()] = step
        inside = gap < -tol
        if inside.any():
            witness.scatter_reduce_(0,ids[inside],mid[inside],reduce='amax')
        ok = low>tol
        bound.scatter_reduce_(0,ids[ok],low[ok],reduce='amin')
        leaves.scatter_add_(0,ids,ok.long())
        keep = (~ok)&(witness[ids]<0)
        if step==depth:
            unresolved.scatter_add_(0,ids,keep.long())
            break
        ids = ids[keep].repeat(2)
        lo,hi = torch.cat((lo[keep],mid[keep])),torch.cat((mid[keep],hi[keep]))
    cert = (witness<0)&(unresolved==0)
    if not torch.isfinite(bound[cert]).all():
        raise ArithmeticError('No resolved leaf.')
    return cert,torch.where(cert,bound,0.),leaves,level,witness,unresolved


@torch.no_grad()
def inspect(net,models,x):
    h = torch.cat([encode(net,u) for u in x.split(512)])
    use = margins(net,h)>0
    n = 0
    for k in range(use.size(1)):
        pts = torch.where(use[:,k]&(use.sum(1)>1))[0]
        if not len(pts):
            continue
        # The observed-state encoder also consumes x/t and t. The nominal gate does not.
        features = encode(models['base'],x[pts])
        y = dict(outputs(models,k,features))
        a,b = y['base'],y['noise_cov']
        targets = use[pts].clone()
        targets[:,k] = False
        membership = [margins(net,encode(net,a+(j/16)*(b-a)))>0 for j in range(17)]
        miss = targets&~torch.stack(membership).any(0)
        index,target = torch.where(miss)
        n += int(targets.sum())
        yield dict(source=k,ordered=int(targets.sum()),old=int((targets&~membership[0]).sum()),
                   missed=len(index)),(pts[index],a[index],b[index],target)
    if not n:
        raise ValueError('No overlaps in the evaluation pool.')


@torch.no_grad()
def main(cfg):
    net,_,x,_,_,ds = inputs(cfg)
    fits = build(net,x,cfg.fit)
    models = {k:fits[k].double() for k in ('base','noise_cov')}
    net.double()
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    summary,details = [],[]
    for fresh in (False,True):
        if cfg.name=='lorenz' and not fresh:
            continue
        cfg.fresh = fresh
        for split,tracks in tests(cfg,ds):
            for info,(idx,a,b,target) in inspect(net,models,tracks.flatten(0,1).double()):
                ok,lower,leaves,level,witness,remaining = certify(net,a,b,target)
                summary.append(dict(split=split,**info,excluded=int(ok.sum()),
                                    reachable=int((witness>=0).sum()),unknown=int((remaining>0).sum())))
                for i in range(len(a)):
                    details.append(dict(split=split,source=info['source'],target=int(target[i]),
                                        point=int(idx[i]),excluded=int(ok[i]),bound=float(lower[i]),
                                        leaves=int(leaves[i]),depth=int(level[i]),witness=float(witness[i]),
                                        remaining=int(remaining[i])))
            print(split,len(details),flush=True)
    table(folder/'segments.csv',summary)
    table(folder/'missed.csv',details)


if __name__=='__main__':
    main(options())
