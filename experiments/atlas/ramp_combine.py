"""End-to-end audit of the protected inverse with the two-risk calibration rule."""
import argparse
import copy

import numpy as np
import torch

from corridor_eval import restore
from ramp_fit import OUT,Scheduled,arguments,blend,data,explicit,generation,risk,rows,table
from ramp_joint import paths


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    start,repair,x,scale,ts,ds,times = data(cfg)
    safe = copy.copy(cfg)
    safe.models = cfg.protected
    end = restore(safe,start,cfg.arm)
    for k,v in end.state_dict().items():
        if not (k.startswith('moe.experts.') and '.decoder.' in k):
            if not torch.equal(v,repair.state_dict()[k]):
                raise ValueError('Unexpected change outside chart decoders.')
    if not cfg.plan:
        nets = [blend(start,end,i/4,i/4) for i in range(5)]
        fit = risk(nets,x,times,13011,4)
        fresh = risk(nets,x,times,13012,4)
        table(dest/'risk.csv',[dict(step=k,t=t,gate=i,inverse=j,fit=a,soft=b,probe=c,probe_soft=d)
              for k,t in enumerate(times) for i in range(5) for j in range(5)
              for (a,b),(c,d) in [(fit[k,i,j],fresh[k,i,j])]])
        return
    raw = rows(OUT/cfg.plan/'risk.csv')
    if [(int(r['step']),float(r['t']),int(r['gate']),int(r['inverse'])) for r in raw]!=[
            (k,t,i,j) for k,t in enumerate(times) for i in range(5) for j in range(5)]:
        raise ValueError('Different time grid.')
    cost = np.array([[float(r[k]) for k in ('fit','soft')] for r in raw]).reshape(-1,5,5,2)
    route = paths(cost)['worst']
    table(dest/'path.csv',[dict(step=k,gate=i,inverse=j) for k,(i,j) in enumerate(route)])
    bank = {p:blend(start,end,p[0]/4,p[1]/4) for p in set(map(tuple,route))}
    table(dest/'check.csv',[dict(gate=i,inverse=j,error=explicit(net,x[:192],ts))
          for (i,j),net in sorted(bank.items())])
    key = 'protected' if cfg.arm=='both' else 'band_path'
    models = {cfg.arm:end,key:Scheduled(times,route,bank)}
    out = []
    for seed in cfg.seeds:
        for v in generation(cfg,models,ds,scale,ts,seed=seed):
            out.append(dict(seed=seed,**v))
            print(seed,v,flush=True)
    table(dest/'samples.csv',out)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--reference',required=True)
    p.add_argument('--protected',required=True)
    p.add_argument('--arm',choices=['both','band'],default='both')
    p.add_argument('--plan')
    run(arguments(parser=p))
