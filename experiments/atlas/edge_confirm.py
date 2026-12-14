"""Denser search and an independent replication with no changes to the fitted maps."""
import argparse

import torch

from edge_eval import config,evaluate,setup
from edge_fit import load
from edge_roots import audit
from readout_eval import splits


@torch.no_grad()
def run(cfg):
    if cfg.train or cfg.sample or cfg.parts!=16:
        raise ValueError('Dense held-out verification only.')
    folder,bank,x,scale,ts,ds = setup(cfg)
    other = load(bank['base'],x,cfg.motion,('motion',))
    bank['motion'] = other['motion']
    values = [(s,[u]) for s,u in splits(cfg,ds) if s!='standard']
    if cfg.metrics:
        evaluate(cfg,folder,bank,x,scale,ts,values)
    else:
        audit(cfg,folder,bank,x,scale,ds,values)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--motion',required=True)
    p.add_argument('--metrics',action='store_true')
    run(config(p))
