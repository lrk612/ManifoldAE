"""Fixed model comparison. Re-solve screened Lorenz crossings on the numerical flow."""
import argparse
import math

import torch

from arc_orbit import orbits
from arc_search import collect,pack
from connected_fit import inputs
from corridor_eval import coverage,restore
from corridor_probe import pair_summary
from coverage_probe import checkpoint
from core.model import BottleneckNet
from pilot import OUT,ROOT
from readout_eval import splits
from report import table
from ribbon_score import scores
from segment_contact import contact,subdivisions
from step_eval import arguments


@torch.no_grad()
def run(cfg):
    folder = OUT/cfg.tag
    folder.mkdir(parents=True,exist_ok=False)
    base,_,x,scale,ts,ds = inputs(cfg)
    unit = scale/math.sqrt(x.size(1))
    phase = BottleneckNet(x.size(1))
    phase.load_state_dict(checkpoint(ROOT/'log/lorenz/x64_z64/seed1/model.pth'))
    phase.to(x.device).double().eval()
    nets = {}
    for tag in ('grow_base','grow_wide','grow_rare','grow_protect'):
        cfg.models = cfg.control if tag=='grow_base' else cfg.treatment
        nets[tag] = restore(cfg,base,tag).double()
    results = []
    for split,run in splits(cfg,ds):
        path = run.double()
        buf = pack([path])
        orbit = orbits(ds,split,*buf[:2])
        data = subdivisions(buf[2],8)
        for tag,net in nets.items():
            cache,_ = collect(net,x.double(),buf,unit,4,.5)
            r = pair_summary(net,phase,buf,cache,orbit,x.double(),unit)
            seam = contact(net,*data,unit)
            score, = scores(dict(normal=net),path,x.double(),scale,ts)
            check = coverage(net,buf[0],scale)
            if score['switches']!=seam['switches']:
                raise ArithmeticError('Changed switches.')
            for key in ('tag','gained_overlap','lost_overlap','switches'):
                del score[key]
            print(split,tag,r['starts'],r['confirmed'],seam['failed'],flush=True)
            # The seam counter 'hidden' differs from the hidden-feature distance ratio.
            r['hidden_ratio'] = r.pop('hidden')
            results.append(dict(split=split,tag=tag,**r,**check,**score,**seam))
    table(folder/'fixed.csv',results)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--control',required=True)
    p.add_argument('--treatment',required=True)
    cfg = arguments(parser=p)
    if cfg.name!='lorenz':
        raise ValueError('Continuous flow check is only available for Lorenz.')
    run(cfg)
