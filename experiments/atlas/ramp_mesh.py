"""Fit on unordered chords and compare decoder losses on the same evaluation meshes."""
import argparse
import copy
import math

import torch

from direction_mesh import run
from pact_decode import training_ties
from pact_surface import chords
from ramp_safe import train,MODES,BAND
from pilot import OUT,SHAPES,prepare


def build(net,x,name,cfg):
    data = chords(x.double())
    p,v,pair,stats = training_ties(copy.deepcopy(net).double(),data)
    unit = math.sqrt(len(x))/float((x-x.mean(0)).norm())
    ts = prepare(name,1)[3] if cfg.seed==1 else net.switch_time
    models = {'start':net}
    rows = []
    for tag in (BAND if cfg.band else MODES):
        with torch.enable_grad():
            model = train(net,x,x,p,v,pair,unit,ts,tag,cfg)
        rows.append(dict(tag=tag,edges=len(data[0]),**stats))
        models[tag] = model
        path = OUT/cfg.tag/str(cfg.seed)/name/(tag+'.pth')
        torch.save([e.decoder.state_dict() for e in model.moe.experts],path)
    return models,rows


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--band',action='store_true')
    p.add_argument('tag')
    p.add_argument('--device',default='cuda')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--size',type=int,default=64)
    p.add_argument('--names',nargs='+',default=SHAPES,choices=SHAPES)
    cfg = p.parse_args()
    cfg.observed = False
    torch.set_num_threads(1)
    for name in cfg.names:
        run(name,cfg,lambda net,x:build(net,x,name,cfg))
