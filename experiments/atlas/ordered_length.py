"""Fixed scalar coordinates impose a decoder-independent cost in ordered variation."""
import argparse
import copy
import math
from pathlib import Path

import numpy as np
import torch

from pilot import OUT,ROOT
import step_field
from lift_model import fit
from report import table
import slope_model
from verify import encode


def variation(x,orders,unit,threshold=0.):
    """Return a weighted sum of lengths and squared norm of the dual differences."""
    length = dual = 0.
    for ids in orders:
        if len(ids)<2:
            continue
        previous = 0.
        for i,j in zip(ids[:-1].split(256),ids[1:].split(256)):
            diff = (x[j].double()-x[i].double())*unit
            if threshold:
                diff[diff.norm(dim=1)<threshold] = 0.
            length += float(diff.norm(dim=1).sum())
            u = torch.nn.functional.normalize(diff,dim=1)
            dual += float((u[0]-previous).square().sum()+u.diff(dim=0).square().sum())
            previous = u[-1]
        # Separate incidence matrices. Do not join chart endpoints.
        dual += float(previous.square().sum())
    return length,dual


def certificates(x,orders,unit,eps=.05):
    """Every subsequence polygon is bounded by the complete ordered polygon."""
    all_ids = torch.cat(orders)
    if not torch.equal(all_ids.sort().values,torch.arange(len(x),device=x.device)):
        raise ValueError('Expected one assignment per observation.')
    stride = 1
    while stride<=max(map(len,orders)):
        subset = []
        for ids in orders:
            if len(ids):
                keep = ids[::stride]
                if (len(ids)-1)%stride:
                    keep = torch.cat([keep,ids[-1:]])
                subset.append(keep)
        for threshold in (0.,2*eps):
            length,d2 = variation(x,subset,unit,threshold)
            cost = math.sqrt(len(x)*d2)
            yield dict(stride=stride,threshold=threshold,length=length,cost=cost,
                       bound=max(0.,length-eps*cost))
        stride *= 2


def greedy(x,ids):
    """One feasible reordering within each fixed chart, starting at minimum z."""
    # Approximate distances suffice to choose an order. Measure it again in double.
    distances = torch.cdist(x[ids],x[ids]).cpu().numpy()
    order = [0]
    used = np.zeros(len(ids),dtype=bool)
    for _ in range(1,len(ids)):
        used[order[-1]] = True
        d = distances[order[-1]]
        d[used] = np.inf
        order.append(int(d.argmin()))
    return ids[order]


def sort_codes(base,x):
    h = torch.cat([encode(base,b) for b in x.split(64)])
    owner = base.moe.gate(h).argmax(1)
    orders,features = [],torch.empty_like(h)
    ties = 0
    for k,e in enumerate(base.moe.experts):
        ids = torch.where(owner==k)[0]
        if len(ids):
            f,z = (torch.cat(u) for u in zip(*(e(t) for t in h[ids].split(64))))
            features[ids] = f
            values,idx = z.squeeze(1).sort(stable=True)
            ties += int((values.diff()==0).sum())
            orders.append(ids[idx])
    return orders,features,ties,owner


@torch.no_grad()
def measure(x,models,scale,cut=None,adjacent=None):
    base = models['base']
    orders,features,ties,owner = sort_codes(base,x)
    unit = scale/math.sqrt(x.shape[1])
    bounds = list(certificates(x,orders,unit))
    best = max(bounds,key=lambda b:b['bound'])
    path = [greedy(x,idx) for idx in orders]
    if any(not torch.equal(i.sort().values,j.sort().values) for i,j in zip(orders,path)):
        raise ArithmeticError('Changed assignment in the free ordering reference.')
    reference = variation(x,path,unit)[0]
    order64,_,ties64,owner64 = sort_codes(copy.deepcopy(base).double(),x.double())
    bound64 = max(r['bound'] for r in certificates(x,order64,unit))
    for tag,net in models.items():
        pred = torch.cat([net.autoencoder.decode(v) for v in features.split(64)])
        if tag=='base' and adjacent is not None:
            adjacent.extend(neighbors(x,pred,orders,cut,scale))
        err = float((pred-x).double().square().mean().sqrt())*scale
        length = variation(pred,orders,unit)[0]
        if any(length+1.e-7<r['length']-err*r['cost'] for r in bounds):
            raise ArithmeticError('Invalid ordered length bound.')
        yield dict(tag=tag,n=len(x),ties=ties,observed=bounds[0]['length'],epsilon=.05,
                   stride=best['stride'],threshold=best['threshold'],sub_length=best['length'],
                   cost=best['cost'],unweighted=max(b['bound'] for b in bounds if not b['threshold']),
                   required=best['bound'],greedy=reference,decoded=length,hard=err,
                   changed=int((owner!=owner64).sum()),required64=bound64,ties64=ties64)


def neighbors(x,out,orders,cut,scale):
    """Gaps between adjacent ordered codes, separated by sample origin."""
    i = torch.cat([ids[:-1] for ids in orders])
    j = torch.cat([ids[1:] for ids in orders])
    part = (i>=cut).long()+(j>=cut).long()
    def gaps(v):
        return torch.cat([(v[a].double()-v[b].double()).square().mean(1).sqrt()*scale
                          for a,b in zip(i.split(256),j.split(256))])
    observed,decoded = gaps(x),gaps(out)
    for k,label in enumerate(('train','cross','test')):
        a,b = observed[part==k],decoded[part==k]
        if len(a):
            yield dict(pair=label,n=len(a),observed=float(a.sum()),decoded=float(b.sum()),
                       median=float(a.quantile(.5)),p95=float(a.quantile(.95)),largest=float(a.max()),
                       far=int((a>.1).sum()),incompatible=int((a>b+.1).sum()))


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag/(cfg.name+'.csv')
    gaps = dest.with_name(cfg.name+'_gaps.csv')
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() or gaps.exists():
        raise FileExistsError(dest)
    def builder(start,x):
        models,log = fit(start,x)
        smooth,control = slope_model.fit(start,x,strict=False)
        models['smooth'] = smooth['smooth']
        table(dest.parent/cfg.name/'slope.csv',control)
        return models,log
    models,x,test,scale = step_field.run(cfg.name,cfg,builder)
    rows,adjacent = [],[]
    for split,pts in [('train',x),('test',test),('union',torch.cat([x,test]))]:
        for row in measure(pts,models,scale,len(x),adjacent if split=='union' else None):
            print(split,row,flush=True)
            rows.append(dict(name=cfg.name,split=split,**row))
    table(dest,rows)
    table(gaps,[dict(name=cfg.name,**r) for r in adjacent])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('name',choices=('lo','cylinder'))
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args())
