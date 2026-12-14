"""Pair fresh initial-noise seeds without changing any fitted model or data split."""
import torch

from chord_check import generation
from connected_fit import inputs
from pilot import OUT
from report import table
from step_eval import arguments
from chart_noise import candidates


@torch.no_grad()
def run(cfg,builder=candidates):
    dest = OUT/cfg.tag
    if cfg.sample or 20261129 in cfg.seeds or len(set(cfg.seeds))!=len(cfg.seeds):
        raise ValueError('Pass distinct, fresh noise seeds.')
    dest.mkdir(exist_ok=True,parents=True)
    net,_,x,scale,ts,ds = inputs(cfg)
    models = builder(cfg,net,x)
    for seed in cfg.seeds:
        path = dest/f'{seed}.csv'
        if path.exists():
            raise FileExistsError(path)
        results = generation(cfg,models,ds,scale,ts,seed=seed)
        table(path,[dict(seed=seed,**r) for r in results])
        print(seed,[round(r['soft_w1'],6) for r in results],flush=True)


if __name__=='__main__':
    run(arguments())
