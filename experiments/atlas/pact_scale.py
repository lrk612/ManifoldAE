"""A necessary score variation for disjoint learned domains at fixed observations."""
import argparse
import copy

import torch

from arc_search import collect,knots,pack,positions
from corridor_eval import restore
from pact_bank import inputs_for_pairs
from pact_members import masks,membership
from pilot import OUT
from report import table
from scale_data import training
from step_eval import arguments
from verify import encode


def ranges(x,y):
    delta = x-y
    return delta.amax(-1)-delta.amin(-1)


def diameter(keys):
    return torch.cdist(keys,keys,compute_mode='donot_use_mm_for_euclid_dist').max()


def separation(points,q,logits,width,unit):
    """Every cross-side pair must pass, including the most similar pair."""
    def minimum(a):
        x,y = a.unbind(1)
        return torch.cdist(x,y,compute_mode='donot_use_mm_for_euclid_dist').amin((1,2))
    s,t = logits.unbind(1)
    osc = ranges(s[:,:,None],t[:,None]).amin((1,2))
    limit = minimum(q)*width
    if (osc>limit+1.e-8).any():
        raise ArithmeticError('Score variation exceeds the linear key bound.')
    member = logits.amax(-1,keepdim=True)-logits<.5
    shared = member.any(2).all(1).any(-1)
    if ((~shared)&(osc<1-1.e-8)).any():
        raise ArithmeticError('Disjoint domains without sufficient variation.')
    return torch.stack([minimum(points)*unit,limit,osc,(~shared).to(osc)],1)


def summarize(net,points,unit):
    gate = net.moe.gate
    values = []
    width = diameter(gate.expert_embeddings*gate.scale)
    for p in points.split(256):
        h = encode(net,p.flatten(0,2))
        q = gate.query_net(h).view(*p.shape[:3],-1)
        s = gate(h).view(*p.shape[:3],-1)
        values.append(separation(p,q,s,width,unit))
    d,limit,osc,apart = torch.cat(values).unbind(1)
    return dict(n=len(d),distance=float(d.median()),diameter=float(width),
                bound=float(limit.median()),variation=float(osc.median()),
                possible=int((limit>=1.-1.e-8).sum()),enough=int((osc>=1.-1.e-8).sum()),
                apart=int(apart.sum()))


def keys(pair,k,n):
    i,j = pair.sort(1).values.unbind(1)
    return (k*n+i)*n+j


def initial(net,x,buf,unit):
    cache,_ = collect(net,x,buf,unit,4,.5)
    pairs,chart,p = [],[],[]
    for k,(a,t) in enumerate(cache):
        if not len(a):
            continue
        a = a.to(x.device)
        w = positions(buf[2],a,t.to(x))
        s = net.moe.gate(encode(net,w))
        valid = (s.amax(1)-s[:,k]<.5).view(-1,2).all(1)
        pairs.append(a[valid])
        chart.append(a[valid,0].new_full((int(valid.sum()),),k))
        p.append(w.view(-1,2,1,x.size(-1))[valid])
    return torch.cat(pairs),torch.cat(chart),torch.cat(p)


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    net,x,_,unit,bank,ids,edges = inputs_for_pairs(cfg)
    net.double()
    tracks = [p.to(x.device,torch.double) for p in training(cfg,x,tracks_only=True)]
    pair,k,roots = initial(net,x.double(),pack(tracks),unit)
    ref = keys(pair,k,len(ids))
    root_m,_ = masks(*membership(net,roots.flatten(0,2),unit))
    if not root_m.gather(1,k.repeat_interleave(2)[:,None]).all():
        raise ArithmeticError('Inactive chart at a training root.')
    groups = {'roots':(roots,ref)}
    fine = knots(edges,8)
    for subset in ('high','random'):
        ix = bank[subset]
        pair = bank['pair'][ix]
        groups[subset] = (fine[pair],keys(pair,bank['k'][ix],len(ids)))
    current = copy.copy(cfg)
    current.models = cfg.gates
    rows = []
    for tag in cfg.modes:
        model = restore(current,net,tag).double()
        for name,(v,code) in groups.items():
            r = summarize(model,v,unit)
            rows.append(dict(tag=tag,subset=name,unique=len(code.unique()),
                             hit=int(torch.isin(code,ref).sum()),found=int(torch.isin(ref,code).sum()),**r))
            print(rows[-1],flush=True)
    table(dest/'scale.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--bank',required=True)
    p.add_argument('--gates',required=True)
    p.add_argument('--modes',nargs='+',required=True)
    run(arguments(parser=p))
