"""Compare sampled and time-aligned cross-track chords during the same refinement."""
import argparse
import copy
import math

import torch

from connected_fit import inputs
from corridor_align import Chords,prepare
from corridor_audit import audit
from corridor_eval import restore
from coverage_probe import checkpoint
from guard import fit
from pilot import OUT,save_state
from project_last import repair
from report import table
from scale_data import training
from step_eval import arguments


def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    net,_,x,scale,ts,_ = inputs(cfg)
    initial = restore(cfg,net,cfg.init)
    state = checkpoint(OUT/cfg.models/cfg.init/f'{cfg.name}.pth')
    runs = [p.to(x) for p in training(cfg,x,tracks_only=True)]
    paired = prepare(runs)
    cfg.mode = 'normal'
    rows,log,detail = [],[],[]
    for policy in cfg.policies:
        tag = cfg.init+'_'+policy
        print(tag,flush=True)
        model = copy.deepcopy(initial)
        extra = None if policy=='none' else Chords(model,paired,scale/math.sqrt(x.size(1)),
                                                   cfg,policy=='align')
        fit(model,x,ts,cfg,pairs=extra)
        sweep = repair(model,x,ts)
        if not all(torch.equal(u,v) for u,v in zip(initial.moe.gate.parameters(),model.moe.gate.parameters())):
            raise ArithmeticError('Changed gate during refinement.')
        delta = 0.
        if tag=='grow_none':
            group = cfg.start.split('/')[1]
            ref = checkpoint(OUT/f'combinedG/{group}/clean/{cfg.name}.pth')
            delta = max(float((p.cpu()-ref['model'][key]).abs().max()) for key,p in model.state_dict().items())
            print('combined parameter deviation',delta,flush=True)
        folder = dest/tag
        folder.mkdir()
        save_state(folder/f'{cfg.name}.pth',dict(state,model=model.state_dict(),
                   corridor=dict(start=cfg.start,seed=cfg.seed,steps=cfg.steps,batch=cfg.batch,mode=tag,
                                 init=cfg.init,models=cfg.models)))
        with torch.no_grad():
            row,charts = audit(model.double().eval(),x.double(),[v.double() for v in runs],scale)
        info = dict(anchors=0,pairs=0,frame=0.,aligned=0.) if extra is None else extra.stats
        rows.append(dict(tag=tag,**row,**info,remaining=sweep[-1]['remaining'],deviation=delta))
        detail.extend(dict(tag=tag,**item) for item in charts)
        log.extend(dict(tag=tag,**item) for item in sweep)
        print(tag,row,flush=True)
    table(dest/'train.csv',rows)
    table(dest/'charts.csv',detail)
    table(dest/'sweeps.csv',log)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--init',choices=('grow','across'),required=True)
    p.add_argument('--policies',nargs='+',choices=('none','frame','align'),default=['none','frame','align'])
    p.add_argument('--steps',type=int,default=5000)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--seed',type=int,default=1)
    run(arguments(parser=p))
