"""Compare both directions at identical switches and generation at identical noise."""
import argparse
import copy
import math

import torch

from arc_search import pack
from braid_eval import check
from chord_check import generation
from connected_fit import inputs
from corridor_eval import restore
from hinge_trace import classify,compare
from pilot import OUT
from readout_eval import splits
from report import table
from segment_contact import subdivisions
from step_eval import arguments,explicit


def bank(cfg,base):
    models = {}
    src = copy.copy(cfg)
    for key,tag in [('band',cfg.reference),('refine',cfg.control)]:
        src.models = tag
        models[key] = restore(src,base,key)
    for tag in cfg.modes:
        if tag in models:
            raise ValueError('Duplicate tag.')
        model = restore(cfg,base,tag)
        check(models['band'],model)
        models[tag] = model
    return models


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    base,_,x,scale,ts,ds = inputs(cfg)
    models = bank(cfg,base)
    if cfg.sample:
        sample = {k:models[k] for k in cfg.modes}
        for k,net in sample.items():
            print(k,explicit(net,x[:128],ts),flush=True)
        rows = []
        for seed in cfg.seeds:
            for r in generation(cfg,sample,ds,scale,ts,seed=seed):
                rows.append(dict(seed=seed,**r))
                print(seed,r,flush=True)
        table(dest/'samples.csv',rows)
        return

    unit = scale/math.sqrt(x.size(1))
    models = {k:v.double() for k,v in models.items()}
    rows = []
    for split,path in splits(cfg,ds):
        _,_,data = pack([path.double()])
        states = classify(models,*subdivisions(data,8),unit)
        for key in cfg.against:
            for r in compare(states,key):
                rows.append(dict(split=split,**r))
        print(split,len(rows),flush=True)
    table(dest/'trace.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--reference',required=True)
    p.add_argument('--control',required=True)
    p.add_argument('--modes',nargs='+',required=True)
    p.add_argument('--against',nargs='+',default=['band','refine','inverse'])
    run(arguments(parser=p))
