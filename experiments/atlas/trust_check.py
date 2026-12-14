"""Compare constrained changes and their controls on the same trajectories."""
import argparse

import torch

from arc_search import tracks
from edge_eval import config,evaluate,setup
from edge_fit import load
from edge_roots import audit
from readout_eval import splits


@torch.no_grad()
def run(cfg):
    if cfg.sample or (cfg.train and not cfg.roots):
        raise ValueError('Use edge_eval for sampling and held-out data for scores.')
    folder,bank,x,scale,ts,ds = setup(cfg)
    if cfg.original:
        for tag,model in load(bank['base'],x,cfg.original,('inner','guided')).items():
            if tag=='base':
                continue
            if tag in bank:
                raise ValueError('Duplicate control.')
            bank[tag] = model
    data = tracks(cfg,x,ds) if cfg.train else ((s,[v]) for s,v in splits(cfg,ds))
    if cfg.roots:
        audit(cfg,folder,bank,x,scale,ds,data)
    else:
        evaluate(cfg,folder,bank,x,scale,ts,data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original')
    p.add_argument('--roots',action='store_true')
    run(config(p))
