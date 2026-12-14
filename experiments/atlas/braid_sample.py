"""Paired unconditional generation on the unmodified Euler schedule."""
import argparse
import copy

import torch

from braid_eval import check
from chord_check import generation
from connected_fit import inputs
from corridor_eval import restore
from pilot import OUT
from report import table
from step_eval import arguments,explicit


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    base,_,x,scale,ts,ds = inputs(cfg)
    models = {}
    ref = copy.copy(cfg)
    jobs = [('band',cfg.before),('side',cfg.first),('joint',cfg.second),('trust',cfg.third)]
    if cfg.controls:
        jobs = [('refine',cfg.first),('decoder',cfg.third),('inverse',cfg.third)]
        ref.models = cfg.before
        band = restore(ref,base,'band')
    for tag,path in jobs:
        ref.models = path
        model = restore(ref,base,tag)
        models[tag] = model
        check(band if cfg.controls else models['band'],model)
        print(tag,explicit(model,x[:128],ts),flush=True)
    rows = []
    for seed in cfg.seeds:
        for r in generation(cfg,models,ds,scale,ts,seed=seed):
            rows.append(dict(seed=seed,**r))
    table(dest/'samples.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('before','first','second','third'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--controls',action='store_true')
    run(arguments(parser=p))
