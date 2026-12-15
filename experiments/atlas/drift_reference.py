"""Score the original K4D2 neural weights on the same observations and paired noise."""
import argparse
import copy
import math

import torch

from chord_check import generation
from connected_fit import inputs
from coverage_probe import fields
from drift_report import BEFORE,AFTER
from flow_test import heldout
from handoff_bank import settings
from handoff_fit import load
from pde_transfer import even
from pilot import OUT,baseline
from readout_eval import splits
from report import table
from step_eval import arguments,explicit
from pde.evaluate import reconstruct


def original(cfg,ds,scale):
    if cfg.name=='lorenz':
        return baseline('lorenz',cfg.device)
    test,ref,models = fields('ks',cfg,('v7',))
    if not torch.equal(test,ds) or ref!=scale:
        raise ValueError('KS normalization or held-out frames differ.')
    return models['v7'].eval().to(cfg.device)


def errors(model,x,scale):
    r = {}
    for f,hard in [('soft',False),('hard',True)]:
        y = reconstruct(model,x,hard)
        e = (x-y).square().mean(1)
        r[f] = float(e.mean().sqrt())*scale
        r[f+'_max'] = float(e.max().sqrt())*scale
    return dict(n=len(x),K=model.moe.n_experts,**r)


def controls(cfg,base):
    if cfg.width:
        from drift_width import MODES
        args = copy.copy(cfg)
        args.fit = cfg.width
        for tag in MODES:
            yield tag,load(args,base,tag+'_fit')
    for path,tags in [(cfg.base,('base','axis')),(cfg.center,('center',)),
                      (cfg.before,BEFORE),(cfg.after,AFTER)]:
        args = copy.copy(cfg)
        args.fit = path
        for tag in tags:
            yield tag,load(args,base,tag+'_fit')


@torch.no_grad()
def run(cfg):
    folder = OUT/cfg.tag
    folder.mkdir(parents=True,exist_ok=False)
    base,_,x,scale,ts,ds = inputs(cfg)
    v7 = original(cfg,ds,scale)
    if not math.isclose(float(ts),.11426481604576111 if cfg.name=='ks' else .42296144366264343,
                        abs_tol=1.e-6):
        raise ValueError('Wrong sampling transition time.')
    if cfg.sample:
        out = []
        for seed in cfg.seeds:
            r, = generation(cfg,dict(v7=v7),ds,scale,ts,seed=seed)
            out.append(dict(seed=seed,**r))
            print(seed,r,flush=True)
        table(folder/'reference_samples.csv',out)
        return
    test = (even(ds.flatten(0,1),1000) if cfg.name=='ks' else
            heldout(ds).to(x).flatten(0,1))
    out = []
    bank = dict(v7=v7,**dict(controls(cfg,base)))
    for tag,model in bank.items():
        err = errors(model,test,scale)
        check = explicit(model,x[:128],ts)
        out.append(dict(tag=tag,split='reference',ts=float(ts),noisy_check=check,**err))
    for key,path in splits(cfg,ds):
        err = errors(v7,path.flatten(0,1).to(x),scale)
        out.append(dict(tag='v7',split=key,ts=float(ts),noisy_check=out[0]['noisy_check'],**err))
    table(folder/'reference.csv',out)


if __name__=='__main__':
    p = settings(argparse.ArgumentParser(description=__doc__))
    p.add_argument('--width')
    for field in ('base','center','before','after'):
        p.add_argument('--'+field,required=True)
    run(arguments(parser=p))
