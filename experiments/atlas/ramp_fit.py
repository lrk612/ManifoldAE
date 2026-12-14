"""Time-conditioned chart repair. Fit on forward corruptions only, freeze before sampling."""
import argparse
import copy

import numpy as np
import torch

from chord_check import generation
from connected_fit import inputs
from corridor_eval import restore
from pact_readout import check
from pilot import OUT
from ramp_path import Scheduled,blend,risk,solve
from report import rows,table
from step_eval import arguments,explicit


TAGS = ('start','gate','inverse','full','last','path')


def alternatives(path,m):
    paths = {key:np.tile(pair,(len(path),1)) for key,pair in
             zip(TAGS,[(0,0),(m,0),(0,m),(m,m),(0,0)])}
    paths['last'][-1] = m
    paths['path'] = path
    return paths


def data(cfg):
    base,_,x,scale,ts,ds = inputs(cfg)
    ref = copy.copy(cfg)
    ref.models = cfg.reference
    start = restore(ref,base,'start')
    gate = restore(ref,base,'unordered')
    end = restore(cfg,base,'unordered_repair')
    check(gate,end)
    mix = blend(start,end,1,0)
    for key,v in gate.state_dict().items():
        if not torch.equal(v,mix.state_dict()[key]):
            raise ValueError('Gate-only counterfactual disagrees with actual checkpoint.')
    times = torch.linspace(.01,.99,100,device=x.device).tolist()
    times = [v for v in times if v>=ts]
    if len(times)<5:
        raise ValueError('Too few post-switch steps.')
    return start,end,x,scale,ts,ds,times


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    start,end,x,scale,ts,ds,times = data(cfg)
    m = 4
    n = len(times)
    print('MoE steps',n,'ts',ts,flush=True)
    if not cfg.plan:
        nets = [blend(start,end,i/m,i/m) for i in range(m+1)]
        fit = risk(nets,x,times,13011,4)
        path = solve(fit[...,0])
        fresh = risk(nets,x,times,13012,4)
        err = np.max(fresh[...,1]-fresh[...,0])
        if not np.isfinite(fresh).all() or err>1.e-5:
            raise ValueError('Invalid fresh corruption risks.')
        table(dest/'risk.csv',[dict(step=k,t=t,gate=i,inverse=j,fit=a,soft=b,probe=c,probe_soft=d)
              for k,t in enumerate(times) for i in range(m+1) for j in range(m+1)
              for (a,b),(c,d) in [(fit[k,i,j],fresh[k,i,j])]])
        print(path.T,flush=True)
        table(dest/'plan.csv',[dict(step=k,t=t,gate=i,inverse=j)
              for k,(t,(i,j)) in enumerate(zip(times,path))])
        return
    plan = rows(OUT/cfg.plan/'plan.csv')
    path = np.array([[int(r['gate']),int(r['inverse'])] for r in plan])
    if ([float(r['t']) for r in plan]!=times or path.shape!=(n,2) or (path[-1]!=m).any()
            or (np.diff(path,axis=0)<0).any() or (np.diff(path,axis=0)>1).any()):
        raise ValueError('Unexpected path or time grid.')
    modes = alternatives(path,m)
    bank = {p:blend(start,end,p[0]/m,p[1]/m)
            for p in set(map(tuple,np.vstack(list(modes.values()))))}
    models = {k:Scheduled(times,v,bank) for k,v in modes.items() if k in cfg.modes}
    checks = []
    for (i,j),model in sorted(bank.items()):
        checks.append(dict(gate=i,inverse=j,error=explicit(model,x[:192],ts)))
    table(dest/'check.csv',checks)
    for k in ('full','last','path'):
        if k in models:
            for key,v in end.state_dict().items():
                if not torch.equal(v,models[k].clean.state_dict()[key]):
                    raise ArithmeticError('Endpoint changed.')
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
    p.add_argument('--plan')
    p.add_argument('--modes',nargs='+',choices=TAGS,default=TAGS)
    run(arguments(parser=p))
