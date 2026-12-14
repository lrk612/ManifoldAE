"""Evaluate changed decoders at the same trajectories and the original chart ties."""
import argparse
import copy
import math

import torch

from arc_search import pack
from connected_fit import inputs
from corridor_eval import coverage,restore
from pact_decode import GATES
from pact_members import compare,membership
from pilot import OUT
from readout_eval import splits
from report import table
from ribbon_score import scores
from segment_contact import contact,subdivisions
from step_eval import arguments


def check(original,current):
    state = original.state_dict()
    if set(state)!=set(current.state_dict()):
        raise ValueError('Model structure changed.')
    for name,v in current.state_dict().items():
        if not (name.startswith('moe.experts.') and '.decoder.' in name):
            if not torch.equal(v,state[name]):
                raise ValueError('Unexpected update outside the expert decoders.')


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    base,_,x,scale,ts,ds = inputs(cfg)
    unit = scale/math.sqrt(x.size(1))
    ref = copy.copy(cfg)
    ref.models = cfg.reference
    nets = {}
    for tag in cfg.modes:
        origin = restore(ref,base,tag).double()
        nets[tag] = origin
        for arm in ('fit','repair'):
            key = tag+'_'+arm
            nets[key] = restore(cfg,base,key).double()
            check(origin,nets[key])
    rows = []
    for split,path in splits(cfg,ds):
        path = path.double()
        buf = pack([path])
        data = subdivisions(buf[2],8)
        before = membership(nets['start'],buf[0],unit)
        for key,net in nets.items():
            frame, = scores(dict(normal=net),path,x.double(),scale,ts)
            seam = contact(net,*data,unit)
            if frame['switches']!=seam['switches']:
                raise ArithmeticError('Changed switches.')
            for name in ('tag','gained_overlap','lost_overlap','switches'):
                del frame[name]
            mask = compare(before,membership(net,buf[0],unit))
            cov = coverage(net,buf[0],scale)
            rows.append(dict(split=split,tag=key,**frame,**seam,**cov,**mask))
            print(split,key,frame['hard'],seam['failed'],cov['uncovered'],flush=True)
    table(dest/'readout.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--reference',required=True)
    p.add_argument('--modes',nargs='+',default=GATES)
    run(arguments(parser=p))
