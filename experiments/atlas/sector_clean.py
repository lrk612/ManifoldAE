"""Evaluate geometric losses with the matched reconstruction-only pretraining."""
import argparse
import math

import torch

from chart_boundary import probe
from cross_flow_eval import trajectory
from flow_test import heldout
from join_collision import Lorenz
from join_flow import summarize
from pilot import OUT,prepare
from report import table
from sector_audit import model
from sector_contact import scan


@torch.no_grad()
def run(tag,source,seed,arms):
    root = OUT/tag
    root.mkdir(parents=True,exist_ok=True)
    paths = [root/f'lorenz_{seed}_{kind}.csv' for kind in ('flow','contacts')]
    if any(f.exists() for f in paths):
        raise FileExistsError(paths)
    ds,x,*_ = prepare('lorenz',1)
    radius = float((x-x.mean(0)).square().sum(1).mean().sqrt())
    tracks = heldout(ds).double()
    nets = {arm:model(source,seed,arm,True).double().eval() for arm in ['difference',*arms]}
    flow = []
    paired = dict(base=nets['difference'],**{a:nets[a] for a in arms})
    for tie in probe(paired,tracks,math.sqrt(x.size(1))/radius):
        if tie['policy']!='hermite':
            continue
        arm = tie.pop('tag')
        if arm=='base':
            arm = 'difference'
        summary,edges = trajectory(nets[arm],tracks,radius)
        if arm=='difference':
            ref = edges
        flow.append(summarize(seed,arm,tracks,summary,edges,tie,ref))
        print(seed,arm,flow[-1]['fail'],flush=True)
    oracle = Lorenz(ds,tracks)
    contacts = [dict(seed=seed,**r) for r in scan(nets.items(),tracks,1/radius,oracle)]
    table(paths[0],flow)
    table(paths[1],contacts)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--arms',nargs='+',required=True)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
