"""Control for expert disagreement with the same training draws, grid and endpoints."""
import argparse

import numpy as np
import torch

from ramp_fit import OUT,Scheduled,arguments,blend,data,explicit,generation,rows,solve,table


def paths(cost):
    a,b = cost[...,0],cost[...,1]
    regret = np.maximum(a-a[:,:1,:1],b-b[:,:1,:1])
    return {'joint':solve(a+b),'worst':solve(regret)}


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    start,end,x,scale,ts,ds,times = data(cfg)
    raw = rows(OUT/cfg.plan/'risk.csv')
    ids = [(int(r['step']),float(r['t']),int(r['gate']),int(r['inverse'])) for r in raw]
    if ids!=[(k,t,i,j) for k,t in enumerate(times) for i in range(5) for j in range(5)]:
        raise ValueError('Different training time grid.')
    modes = paths(np.array([[float(r[k]) for k in ('fit','soft')] for r in raw]).reshape(-1,5,5,2))
    table(dest/'paths.csv',[dict(tag=tag,step=k,gate=i,inverse=j)
          for tag,path in modes.items() for k,(i,j) in enumerate(path)])
    bank = {p:blend(start,end,p[0]/4,p[1]/4)
            for p in set(map(tuple,np.vstack(list(modes.values()))))}
    models = {k:Scheduled(times,v,bank) for k,v in modes.items()}
    table(dest/'check.csv',[dict(gate=i,inverse=j,error=explicit(model,x[:192],ts))
          for (i,j),model in sorted(bank.items())])
    out = []
    for seed in cfg.seeds:
        for row in generation(cfg,models,ds,scale,ts,seed=seed):
            out.append(dict(seed=seed,**row))
            print(seed,row,flush=True)
    table(dest/'samples.csv',out)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--reference',required=True)
    p.add_argument('--plan',required=True)
    run(arguments(parser=p))
