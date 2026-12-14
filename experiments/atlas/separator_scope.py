"""Compare sampling in observation space with an early learned reconstruction."""
import argparse
import math

import torch

from arc_search import pack
from connected_fit import inputs
from corridor_audit import track_ids
from corridor_eval import restore
from coverage_probe import checkpoint
from pilot import OUT
from readout_eval import splits
from report import table
from scale_data import training
from separator_geom import candidates,geometry,neighbors,observe
from separator_rank import contains,keys,mine,predict,statistics
from spatial_fit import margins
from step_eval import arguments
from verify import encode


def permitted(net,samples):
    h = torch.cat([encode(net,x)
                   for x in samples.flatten(0,1).split(2048)])
    return margins(net,h).unflatten(0,(-1,3)).amin(1)>0,h[1::3]


@torch.no_grad()
def extend(net,packed,runs,unit,observed):
    """Select a second pool using only the initial model. All planes still use raw data."""
    _,ids,_ = packed
    samples,orig,_,_ = observed
    live,h = permitted(net,samples)
    track = track_ids(runs)[ids]
    selections = [orig]
    for k,m in enumerate(net.moe.experts):
        use = torch.where(live[:,k])[0]
        if len(use)<2:
            continue
        y = net.autoencoder.decode(m(h[use])[0])
        selections.append(use[neighbors(y,track[use],min(16,len(use)-1))])
    pair = torch.cat(selections)
    code = (pair[:,0]*len(ids)+pair[:,1]).unique()
    p = torch.stack([code//len(ids),code%len(ids)],1)
    return (samples,*geometry(samples,p,unit))


def ceiling(net,packed,runs,unit,samples,early,late):
    """Account for every newly detected pair, even if the acquisition missed it."""
    obs,ids,_ = packed
    current = late['inside']
    fresh = current[~contains(early['all'],current)]
    chart = fresh//len(obs)**2
    left = torch.stack([fresh//len(obs)%len(obs),fresh%len(obs)],1)
    ab = torch.searchsorted(ids,left)
    if not torch.equal(ids[ab],left):
        raise ArithmeticError('Unknown edge.')
    runs = track_ids(runs)[left]
    diff = runs[:,0]!=runs[:,1]
    active,_ = permitted(net,samples)
    shared = active[ab,chart[:,None]].all(1)
    p,_,_ = geometry(samples,ab[diff&shared],unit)
    return dict(new=len(fresh),same=int((~diff).sum()),boundary=int((diff&~shared).sum()),
                inseparable=int((diff&shared).sum())-len(p),available=len(p))


@torch.no_grad()
def compare(net,after,x,runs,unit):
    packed = pack(runs)
    initial = mine(net,x,packed,unit)
    observed = observe(packed,runs,unit)
    expanded = extend(net,packed,runs,unit,observed)
    obs,ids,_ = packed
    a,k,_,_,_ = candidates(net,observed)
    first = keys(k,ids[a],len(obs))
    forecast = predict(net,expanded,packed)
    mask = contains(first,forecast[0])
    if int(mask.sum())!=len(first):
        raise ArithmeticError('Lost an observed pair during extension.')
    raw = tuple(v[mask] for v in forecast)
    later = mine(after,x,packed,unit)
    total = ceiling(net,packed,runs,unit,observed[0],initial,later)
    results = []
    for label,data in [('observed',raw),('union',forecast)]:
        for exclusion in ('all','halo'):
            for r in statistics(initial,later,data,exclusion):
                results.append(dict(source=label,**r))
    print(total,flush=True)
    return results,total


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    base,_,x,scale,_,ds = inputs(cfg)
    early = restore(cfg,base,'grow').double()
    late = restore(cfg,base,'grow')
    late.load_state_dict(checkpoint(OUT/cfg.after/'grow_none'/f'{cfg.name}.pth')['model'])
    late.double()
    unit = scale/math.sqrt(x.size(1))
    if cfg.held:
        groups = [(s,[p.double()]) for s,p in splits(cfg,ds) if s not in ('standard','val_bursts')]
    else:
        groups = [('train',[p.to(x.device,torch.float64) for p in training(cfg,x,tracks_only=True)])]
    metrics,limits = [],[]
    for s,runs in groups:
        print(s,flush=True)
        rows,limit = compare(early,late,x.double(),runs,unit)
        metrics.extend(dict(split=s,**r) for r in rows)
        limits.append(dict(split=s,**limit))
    table(dest/'scope.csv',metrics)
    table(dest/'limits.csv',limits)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--after',required=True)
    p.add_argument('--held',action='store_true')
    run(arguments(parser=p))
