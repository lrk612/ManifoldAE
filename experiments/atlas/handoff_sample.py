"""Generation tests with shared initial noise and explicit per-expert decoding."""
import argparse

import torch

from chord_check import generation
from connected_fit import inputs
from corridor_eval import restore
from handoff_bank import settings
from handoff_roots import models
from handoff_split import MODES
from pilot import OUT
from report import table
from step_eval import arguments,explicit


def parser():
    p = settings(argparse.ArgumentParser(description=__doc__))
    p.add_argument('--fit',required=True)
    p.add_argument('--fitted-only',action='store_true',help='Only generate with fitted decoders.')
    p.add_argument('--reference-fit',help='Use these weights for the original gate controls.')
    p.add_argument('--modes',nargs='+',default=MODES)
    return p


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    base,_,x,scale,ts,ds = inputs(cfg)
    bank = models(cfg,base,restore(cfg,base,cfg.parent))
    if cfg.fitted_only:
        bank = {tag:m for tag,m in bank.items() if tag.endswith('_fit')}
    for tag,m in bank.items():
        print(tag,explicit(m,x[:128],ts),flush=True)
    log = []
    for seed in cfg.seeds:
        for row in generation(cfg,bank,ds,scale,ts,seed=seed):
            log.append(dict(seed=seed,**row))
            print(seed,row,flush=True)
    table(dest/'samples.csv',log)


if __name__=='__main__':
    run(arguments(parser=parser()))
