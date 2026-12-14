"""Build alternative training targets using only observations and the initial model."""
import argparse
import math

import torch

from arc_search import knots,pack
from connected_fit import inputs
from corridor_eval import restore
from coverage_probe import checkpoint
from pact_members import membership
from pact_plan import plans
from pilot import OUT
from report import table
from scale_data import training
from step_eval import arguments


def inputs_for_pairs(cfg):
    base,_,x,scale,ts,_ = inputs(cfg)
    model = restore(cfg,base,'grow_wide')
    raw = checkpoint(OUT/cfg.bank/'selected.pth')
    if (raw['name'],raw['start'],raw['models'])!=(cfg.name,cfg.start,cfg.models):
        raise ValueError('Mismatched example bank.')
    bank = {k:v.to(x.device) for k,v in raw['bank'].items()}
    tracks = [p.to(x.device,torch.double) for p in training(cfg,x,tracks_only=True)]
    _,ids,edges = pack(tracks)
    return model,x,ts,scale/math.sqrt(x.size(1)),bank,ids,edges


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    model,x,_,unit,bank,ids,edges = inputs_for_pairs(cfg)
    points = knots(edges,2).to(x)
    s,e = [v.view(len(ids),3,-1) for v in membership(model,points.flatten(0,1),unit)]
    rows,targets = [],{}
    for subset in ('high','random'):
        data,out = plans(bank,bank[subset],ids,s,e)
        for tag,item in out.items():
            targets[subset+'_'+tag] = {k:v.cpu() for k,v in item.items()}
        for row in data:
            rows.append(dict(subset=subset,**row))
            print(subset,row,flush=True)
    table(dest/'plans.csv',rows)
    torch.save(dict(name=cfg.name,start=cfg.start,bank=cfg.bank,targets=targets),dest/'targets.pth')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--bank',required=True)
    run(arguments(parser=p))
