"""Re-evaluate projected decoder domains and signed routing on fixed candidate sites."""
import argparse

import torch

from arc_eval import scores
from arc_search import tracks
from chord_check import generation
from receiver_audit import measure
from receiver_eval import config,setup,verify_codes
from receiver_offer import restore
from receiver_project import load
from report import table


@torch.no_grad()
def run(cfg):
    folder,bank,x,scale,ts,ds = setup(cfg)
    load(cfg,x,bank)
    restore(cfg,bank,x)
    bank = {key:bank[key] for key in ('base','old','union','signed','teach','safe')}
    verify_codes(bank,x[:128].double(),ts)
    if cfg.sample:
        if cfg.train:
            raise ValueError('Use generation reference data only for evaluation.')
        for model in bank.values():
            model.float()
        for seed in cfg.seeds:
            result = generation(cfg,bank,ds,scale,ts,seed=seed)
            table(folder/f'{seed}.csv',[dict(seed=seed,**r) for r in result])
            print(seed,[round(r['soft_w1'],7) for r in result],flush=True)
        return
    if cfg.search:
        measure(cfg,folder,bank,x,scale,ds)
        return
    if cfg.train:
        raise ValueError('Score only independent trajectories.')
    results = []
    for split,v in tracks(cfg,x,ds):
        for r in scores(cfg,bank,v[0].double(),scale,x.double(),ts):
            print(split,r['tag'],r['tie_fail'],r['tie'],round(r['soft'],7),
                  round(r['hard'],7),r['secants'],flush=True)
            results.append(dict(split=split,**r))
    table(folder/'scores.csv',results)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--projection',required=True)
    p.add_argument('--offer',required=True)
    p.add_argument('--search')
    p.add_argument('--sites')
    run(config(p))
