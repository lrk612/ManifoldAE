"""Compare fixed-coordinate chart assignments and normal gate calibration."""
import argparse
import math

import torch

from arc_eval import scores
from arc_search import options,pack,tracks
from chord_check import generation
from connected_fit import inputs
from pilot import OUT
from readout_eval import splits
from receiver_audit import count_roots
from receiver_eval import verify_codes
from receiver_fit import signature
from report import table
from scale_fit import build
from segment_calibrate import attach,fit
from segment_contact import contact,subdivisions
from segment_mine import load
from segment_route import restore


def calibrate(cfg,folder,base,bank,x,ds,unit):
    (_,runs), = tracks(cfg,x,ds)
    paths = [v.double() for v in runs]
    params,rows = {},[]
    for tag,net in bank.items():
        if tag=='base':
            continue
        state,rec = fit(base,net,paths,unit,d=2)
        attach(base,net,state)
        params[tag] = tuple(a.cpu() for a in state)
        rows.append(dict(tag=tag,**rec))
        print(rows[-1],flush=True)
    torch.save(dict(sources={k:signature(net,x) for k,net in bank.items()},params=params),
               folder/'normal.pth')
    table(folder/'normal.csv',rows)


@torch.no_grad()
def run(cfg):
    raw,_,x,scale,ts,ds = inputs(cfg)
    base = build(raw,x,cfg.fit)['base'].double().eval().requires_grad_(False)
    bank = restore(base,x,cfg.routes)
    unit = scale/math.sqrt(x.size(1))
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    if cfg.train:
        if cfg.sample or cfg.calib:
            raise ValueError('The training stage only fits the gate calibration.')
        return calibrate(cfg,folder,base,bank,x,ds,unit)
    if cfg.calib:
        state = torch.load(OUT/cfg.calib/'normal.pth',map_location='cpu',weights_only=True)
        if state['sources']!={k:signature(m,x) for k,m in bank.items()}:
            raise ValueError('Mismatched gates.')
        for k,v in state['params'].items():
            bank[k+'_normal'] = attach(base,bank[k],v)
    verify_codes(bank,x[:128].double(),ts)
    if cfg.sample:
        for model in bank.values():
            model.float()
        for seed in cfg.seeds:
            rows = generation(cfg,bank,ds,scale,ts,seed=seed)
            table(folder/f'{seed}.csv',[dict(seed=seed,**r) for r in rows])
        return
    data = []
    for split,v in splits(cfg,ds):
        path = v.double()
        if cfg.audit=='roots':
            directory = cfg.fresh_roots if split in ('20270905','20270912') else cfg.roots
            cache = load(directory,base,pack([path]),split)
            for k,p in enumerate(cache):
                data.extend(dict(split=split,**r) for r in count_roots(bank,k,p.to(path),unit))
        elif cfg.audit=='contact':
            pts,vel = subdivisions(pack([path])[2],8)
            for tag,m in bank.items():
                data.append(dict(split=split,tag=tag,**contact(m,pts,vel,unit)))
        else:
            data.extend(dict(split=split,**r) for r in scores(cfg,bank,path,scale,x.double(),ts))
        print(split,len(data),flush=True)
    table(folder/(cfg.audit+'.csv'),data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--routes',required=True)
    p.add_argument('--calib')
    p.add_argument('--audit',choices=['roots','contact','scores'],default='scores')
    p.add_argument('--roots')
    p.add_argument('--fresh-roots')
    run(options(p))
