"""Re-evaluate grouped feasibility after paired inverse fitting, with original scores."""
import argparse
import math

import torch

from arc_gate import risk
from arc_search import knots,tracks
from connected_fit import inputs
from patch_cover import cover
from patch_split import isolated,split,valid
from pilot import OUT
from receiver_sites import archive
from report import table
from reserve_eval import bank_for
from reserve_fit import options_for
from scale_fit import build


@torch.no_grad()
def run(cfg):
    if not cfg.train or cfg.sample:
        raise ValueError('Only training trajectories.')
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    raw,_,x,scale,_,ds = inputs(cfg)
    base = build(raw,x,cfg.fit)['base'].double().eval().requires_grad_(False)
    unit = scale/math.sqrt(x.size(1))
    (_,v), = tracks(cfg,x,ds)
    packed,wide = archive(base,v,cfg.search,'train')
    sites,_,labels = risk(base,packed,wide)
    pair,time = [torch.cat([r[j] for r in wide]) for j in (0,1)]
    edges,local = torch.unique(pair,sorted=True,return_inverse=True)
    local = local.reshape_as(pair)
    net = bank_for(cfg,base,x)['pair']
    # The bounded screen is always measured from the same uncorrected gate.
    net.moe.gate = base.moe.gate
    grid = torch.cat([valid(net,knots(tuple(q[b] for q in packed[2]),16),unit)
                      for b in edges.split(512)])
    ends = valid(net,sites[:,None],unit)[:,0]
    results = []
    for j,tag in enumerate(('bounded','unbounded')):
        g,e = grid[...,j],ends[...,j]
        for n in (1,4,16,0):
            args = split(g,e,local,time,labels,n) if n else isolated(g,e,local,labels)
            rec = cover(*(u.cpu().numpy() for u in args))
            results.append(dict(tag=tag,parts=n,**rec))
            print(tag,n,rec,flush=True)
    table(folder/'split.csv',results)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inverse',required=True)
    p.add_argument('--search',required=True)
    run(options_for(p))
