"""Compare the existence of eligible receivers and actual changes of chart ownership."""
import argparse
import math

import torch

from arc_eval import scores
from arc_search import pack
from chord_check import generation
from connected_fit import inputs
from patch_capacity import evaluate
from pilot import OUT
from readout_eval import splits
from receiver_audit import count_roots
from receiver_eval import verify_codes
from report import table
from reserve_fit import models,options_for
from scale_fit import build
from segment_contact import contact,subdivisions
from segment_mine import load


def bank_for(cfg,base,x):
    state = torch.load(OUT/cfg.inverse/'inverse.pth',map_location='cpu',weights_only=True)
    return models(base,x,cfg,state)


@torch.no_grad()
def run(cfg):
    if cfg.train:
        raise ValueError('Use held-out trajectories or generation seeds.')
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    raw,_,x,scale,ts,ds = inputs(cfg)
    base = build(raw,x,cfg.fit)['base'].double().eval().requires_grad_(False)
    bank = bank_for(cfg,base,x)
    if cfg.offers:
        from reserve_route import restore
        bank = restore(bank,x,cfg.offers)
    verify_codes(bank,x[:128].double(),ts)
    if cfg.sample:
        for model in bank.values():
            model.float()
        for seed in cfg.seeds:
            data = generation(cfg,bank,ds,scale,ts,seed=seed)
            table(folder/f'{seed}.csv',[dict(seed=seed,**r) for r in data])
        return
    unit = scale/math.sqrt(x.size(1))
    records,counts = [],[]
    for split,v in splits(cfg,ds):
        path = v.double()
        if cfg.audit=='roots':
            directory = cfg.fresh_roots if split in ('20270905','20270912') else cfg.roots
            cache = [p.to(path) for p in load(directory,base,pack([path]),split)]
            counts.extend(dict(split=split,**r) for r in evaluate(bank,cache,unit))
            for k,p in enumerate(cache):
                records.extend(dict(split=split,**r) for r in count_roots(bank,k,p,unit))
            print(split,[(r['tag'],r['bad']) for r in counts if r['split']==split],flush=True)
        elif cfg.audit=='contact':
            pts,vel = subdivisions(pack([path])[2],8)
            for tag,m in bank.items():
                records.append(dict(split=split,tag=tag,**contact(m,pts,vel,unit)))
        else:
            records.extend(dict(split=split,**r) for r in scores(cfg,bank,path,scale,x.double(),ts))
        print(split,len(records),flush=True)
    table(folder/(cfg.audit+'.csv'),records)
    if counts:
        table(folder/'floor.csv',counts)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inverse',required=True)
    p.add_argument('--offers')
    p.add_argument('--audit',choices=['roots','contact','scores'],default='scores')
    p.add_argument('--roots')
    p.add_argument('--fresh-roots')
    run(options_for(p))
