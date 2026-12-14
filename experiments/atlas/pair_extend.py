"""Separate unsupported decoder queries from a failure of the learned chart order."""
import copy

import torch

from pair_eval import groups,run
from pair_kernel import readout
from pair_model import arguments
from pair_pool import pool
from pair_shortcut import graph,prune,target
from pair_slope import fit
from path_fit import pool as augment
from pilot import OUT
from report import table
from verify import encode


def support(scores,z):
    active = scores.amax(1,keepdim=True)-scores<6.
    low = z.masked_fill(~active,torch.inf).amin(0)
    high = z.masked_fill(~active,-torch.inf).amax(0)
    return low,high


def outside(g,z,limits):
    low,high = limits
    owned = g.argmax(1,keepdim=True)
    return int(((z<low)|(z>high)).gather(1,owned).sum())


def aligned(p,train,path):
    """Continue an endpoint target along a validated training-only extension."""
    a = copy.copy(p)
    n = len(p.raw)
    extra = torch.arange(n,len(train),device=p.order.device)
    a.raw = train.to(p.raw)
    a.order = torch.cat([p.order,extra])
    # Translate path indices to the same shuffled indexing used by the trainer.
    order = a.order.argsort()[path.to(p.order.device)]
    a.weight = torch.cat([p.weight,p.weight.new_zeros(len(extra),p.K)])
    a.ref = torch.cat([p.ref,p.ref.new_zeros(len(extra),p.K,1)])
    a.nbr = torch.cat([p.nbr,p.nbr.new_zeros(len(extra),p.degree)])
    y = ((a.raw[a.order[order]]-p.mean)@p.axes@p.axes0)/p.radius
    for ids,v in [(order,y),(order.flip(0),y.flip(0))]:
        start = int(torch.where(ids<n)[0][0])
        if not start:
            continue
        end = int(torch.where(ids<n)[0][-1])+1
        anchor = ids[start]
        k = p.scores[anchor].argmax()
        # Slope in units of graph distance. Reject inconsistent local orientation.
        j = ids[start:end]
        active = p.weight[j,k]>0
        ok = active[1:]&active[:-1]
        slope = p.ref[j,k,0].diff()[ok]/v[start:end].diff(dim=0).norm(dim=1)[ok]
        if not len(slope) or not ((slope>0).all() or (slope<0).all()):
            raise ValueError('Cannot continue a folded chart.')
        delta = v[:start+1].diff(dim=0).norm(dim=1).flip(0).cumsum(0).flip(0)
        a.ref[ids[:start],k,0] = p.ref[anchor,k,0]-delta*slope.median()
        a.weight[ids[:start],k] = 1.
        # Only the new rows acquire new graph edges.
        j = torch.arange(start,device=ids.device)
        a.nbr[ids[:start]] = ids[j[:,None]+1+torch.arange(p.degree,device=ids.device)]
    return a


@torch.no_grad()
def codes(net,x):
    ys = []
    for u in x.split(64):
        h = encode(net,u)
        ys.append((net.moe.gate(h),torch.cat([e(h)[1] for e in net.moe.experts],1)))
    return [torch.cat(v) for v in zip(*ys)]


@torch.no_grad()
def experiment(cfg):
    folder = OUT/cfg.tag
    if any((folder/f).exists() for f in ('extent.csv','extend.csv','extension.csv')):
        raise FileExistsError(folder)
    p = pool(cfg)
    if p.d!=1:
        raise ValueError('A scalar expert is required for interval coverage.')
    adj,_ = graph((p.a@p.axes0).cpu().double().numpy(),p.degree)
    revised = target(p,prune(adj)[0])
    if revised is not None:
        p.ref = revised
    train,ids = augment(p.raw.cpu(),'expand',folder)
    expanded = aligned(p,train,ids) if len(train)>len(p.raw) else None
    data,_ = groups(cfg,p)
    rows = []
    cfg.modes = ['native'] if expanded is None else ['native','readout','joint']

    def loader(p,cfg,mode,folder):
        a = expanded if mode=='joint' else p
        net = fit(a,cfg,'quad_slope',folder)
        if mode=='readout':
            net = readout(net,expanded)
        fitted = p if mode=='native' else expanded
        limits = support(*codes(net,fitted.raw))
        for split,x in data.items():
            g,z = codes(net,x.to(p.a))
            rows.append(dict(mode=mode,split=split,fitted=len(fitted.raw),n=len(x),
                             outside=outside(g,z,limits)))
        return net
    run(cfg,loader,'extend',p)
    table(folder/'extent.csv',rows)


if __name__=='__main__':
    experiment(arguments())
