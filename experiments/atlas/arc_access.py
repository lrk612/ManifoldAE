"""Test whether fixed experts admit a different assignment at mined intersections."""
import argparse
import math
import torch

from arc_search import knots,options,pack,positions,tracks
from connected_fit import inputs
from pilot import OUT
from report import table
from scale_fit import build,identity
from verify import encode


def load_cache(root,base,v,split):
    packed = pack([u.double() for u in v])
    state = torch.load(root/f'{split}.pth',map_location='cpu',weights_only=True)
    if (state['split']!=split or state['counts']!=[list(u.shape) for u in v]
            or state['digest']!=identity(base,packed[0])
            or len(state['cache'])!=len(base.moe.experts)):
        raise ValueError('Model or trajectory mismatch.')
    return packed,[(p.to(packed[1]),t.to(packed[0])) for p,t in state['cache']]


def alternatives(net,u,unit):
    """Rows are one root and five samples of the same time edge."""
    scores,errors = [],[]
    for p in u.flatten(0,1).split(1024):
        h = encode(net,p)
        scores.append(net.moe.gate(h))
        errors.append(torch.stack([(net.autoencoder.decode(e(h)[0])-p).norm(dim=1)*unit
                                   for e in net.moe.experts],1))
    return tuple(torch.cat(q).unflatten(0,u.shape[:2]) for q in (scores,errors))


def conflicts(net,packed,cache,unit):
    _,ids,data = packed
    groups,all_p,all_s,all_e = [],[],[],[]
    for k,(pair,t) in enumerate(cache):
        if not len(t):
            continue
        p = positions(data,pair,t)
        score = net.moe.gate(encode(net,p))
        good = (score.amax(1)-score[:,k]<.5).reshape(-1,2).all(1)
        if not good.any():
            continue
        take = pair[good]
        p = p.reshape(-1,2,p.size(-1))[good].flatten(0,1)
        curve = knots(tuple(v[take.flatten()] for v in data),4)
        groups.append(take.new_full((len(take),),k))
        all_p.append(torch.cat([p[:,None],curve],1))
        all_s.append(ids[take])
        all_e.append(t[good])
    if not groups:
        return
    k = torch.cat(groups)
    p = torch.cat(all_p)
    scores,errors = alternatives(net,p,unit)
    if not torch.isfinite(scores).all() or not torch.isfinite(errors).all():
        raise ValueError('Nonfinite expert output.')
    return k,p.unflatten(0,(-1,2)),scores.unflatten(0,(-1,2)),errors.unflatten(0,(-1,2)),torch.cat(all_s),torch.cat(all_e)


def feasibility(k,s,e):
    """Screen a single fixed substitute per side. Ignore its other conflicts here."""
    alt = torch.arange(s.size(-1),device=s.device)!=k[:,None]
    gap = s.amax(3,keepdim=True)-s
    fit = (e<=.05)&alt[:,None,None]
    center = fit[:,:,0]
    edge = fit.all(2)
    # To dislodge k from the open support, some other score must beat it by .5.
    # A single alternative must also beat every other score to own that point.
    before = s.gather(3,k[:,None,None,None].expand(-1,2,s.shape[2],1))
    change = torch.maximum(gap,.5+before-s)
    price = change.amax(2).masked_fill(~edge,torch.inf)
    return center,edge,gap,price


def summary(record,unit):
    k,p,s,e,ids,t = record
    center,edge,gap,price = feasibility(k,s,e)
    top = (s[:,:,0].argmax(2)==k[:,None]).all(1)
    error = e[:,:,0].gather(2,k[:,None,None].expand(-1,2,1)).squeeze(-1).amax(1)
    dist = (p[:,0,0]-p[:,1,0]).norm(dim=1)*unit
    data = dict(a=ids[:,0],b=ids[:,1],u=t[:,0],v=t[:,1],expert=k,distance=dist,
                top=top,pass_both=error<=.05,error=error,point=center.any((1,2)),
                point_in=(center&(gap[:,:,0]<.5)).any((1,2)),edge=edge.any((1,2)),
                edge_in=(edge&(gap<.5).all(2)).any((1,2)),
                near=(price<=1.).any((1,2)),cost=price.amin((1,2)))
    return [dict(zip(data,values)) for values in zip(*[v.tolist() for v in data.values()])]


@torch.no_grad()
def run(cfg):
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    net,_,x,scale,_,ds = inputs(cfg)
    base = build(net,x,cfg.fit)['base'].double()
    unit = scale/math.sqrt(x.size(1))
    results = []
    for split,v in tracks(cfg,x,ds):
        packed,cache = load_cache(OUT/cfg.search,base,v,split)
        group = conflicts(base,packed,cache,unit)
        data = summary(group,unit) if group is not None else []
        for cut in (0.,.001,.01):
            rows = [r for r in data if r['distance']>cut]
            for subset in ('all','top'):
                take = [r for r in rows if subset=='all' or r['top']]
                record = dict(split=split,cut=cut,subset=subset,n=len(take))
                for key in ('pass_both','point','point_in','edge','edge_in','near'):
                    record[key] = sum(int(r[key]) for r in take)
                results.append(record)
                print(*record.values(),flush=True)
        if data:
            table(folder/f'{split}.csv',data)
    table(folder/'access.csv',results)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--search',required=True)
    run(options(p))
