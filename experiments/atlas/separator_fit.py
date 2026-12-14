"""Paired interventions after freezing chart domains, without readout projection."""
import argparse
import copy
import math

import torch

from connected_fit import inputs
from corridor_audit import audit
from corridor_eval import restore
from coverage_probe import checkpoint
from guard import fit
from pilot import OUT,save_state
from report import table
from scale_data import training
from separator_loss import MODES,Separation,bank
from step_eval import arguments


def run(cfg,prepare=bank,loss=Separation):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    net,_,x,scale,ts,_ = inputs(cfg)
    start = restore(cfg,net,cfg.init)
    state = checkpoint(OUT/cfg.models/cfg.init/f'{cfg.name}.pth')
    tracks = [v.to(x.device,torch.float64) for v in training(cfg,x,tracks_only=True)]
    unit = scale/math.sqrt(x.size(1))
    pool = prepare(copy.deepcopy(start).double(),x.double(),tracks,unit)
    print('training pairs',len(pool[2]),flush=True)
    cfg.mode = 'normal'
    rows = []
    for mode in cfg.policies:
        tag = cfg.init+'_'+mode
        print(tag,flush=True)
        model = copy.deepcopy(start)
        pairs = None if mode=='base' else loss(pool,mode,unit,cfg)
        fit(model,x,ts,cfg,pairs)
        for key,v in model.state_dict().items():
            if key.startswith(('autoencoder.encoder.','moe.gate.')) and not torch.equal(v,start.state_dict()[key]):
                raise ArithmeticError('Changed gate or encoder.')
        where = dest/tag
        where.mkdir()
        save_state(where/f'{cfg.name}.pth',dict(state,model=model.state_dict(),
                   corridor=dict(mode=tag,start=cfg.start,init=cfg.init,models=cfg.models,
                                 seed=cfg.seed,steps=cfg.steps,batch=cfg.batch,projection=False)))
        with torch.no_grad():
            row,_ = audit(model.double().eval(),x.double(),tracks,scale)
        rows.append(dict(tag=tag,pairs=len(pool[2]),**row))
        print(tag,row,flush=True)
    table(dest/'train.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--init',choices=('grow','across'),required=True)
    p.add_argument('--steps',type=int,default=5000)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--policies',nargs='+',choices=MODES,default=MODES)
    run(arguments(parser=p))
