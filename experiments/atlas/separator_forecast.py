"""Freeze candidate scores before mining subsequent training checkpoints."""
import math

import torch

from arc_search import pack
from connected_fit import inputs
from coverage_probe import checkpoint
from pilot import OUT
from report import table
from scale_data import training
from separator_geom import observe
from separator_rank import mine,predict,statistics
from step_eval import arguments


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    net,_,x,scale,_,_ = inputs(cfg)
    net.double().eval()
    unit = scale/math.sqrt(x.size(1))
    runs = [v.to(x.device,torch.float64) for v in training(cfg,x,tracks_only=True)]
    packed = pack(runs)
    observed = observe(packed,runs,unit)
    results = []
    for name,start,end in [('grow','QB/grow','QF/grow_none'),('across','QB/across','QG/across_frame'),
                           ('joint',None,'QB/grow')]:
        def restore(path):
            job,mode = path.split('/')
            base = OUT/('study'+job)/cfg.tag.split('/')[-1]/mode
            net.load_state_dict(checkpoint(base/f'{cfg.name}.pth')['model'])
        if start:
            restore(start)
        else:
            net.load_state_dict(checkpoint(OUT/cfg.start/f'{cfg.name}.pth')['model'])
        early = mine(net,x.double(),packed,unit)
        pred = predict(net,observed,packed)
        print('scored',name,len(pred[0]),flush=True)
        restore(end)
        late = mine(net,x.double(),packed,unit)
        for exclusion in ('all','halo'):
            rows = statistics(early,late,pred,exclusion)
            results.extend(dict(tag=name,**r) for r in rows)
            print(name,rows[-1],flush=True)
    table(dest/'risk.csv',results)


if __name__=='__main__':
    run(arguments())
