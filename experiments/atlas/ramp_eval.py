"""Measure transition derivatives on held-out frames as well as actual trajectory switches."""
import argparse
import copy
import math

import torch

from arc_search import pack
from connected_fit import inputs
from corridor_eval import coverage,restore
from pact_members import compare,membership
from pact_readout import check
from pilot import OUT
from ramp_safe import MODES,BAND
from readout_eval import splits
from report import table
from ribbon_score import scores
from segment_contact import contact,subdivisions
from step_eval import arguments
from step_overlap import overlap


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    base,_,x,scale,ts,ds = inputs(cfg)
    unit = scale/math.sqrt(x.size(1))
    ref = copy.copy(cfg)
    ref.models = cfg.reference
    original = restore(ref,base,'unordered_repair').double()
    nets = {tag:restore(cfg,base,tag).double() for tag in (BAND if cfg.band else MODES)}
    for net in nets.values():
        check(original,net)
    rows = []
    for split,path in splits(cfg,ds):
        path = path.double()
        points,_,segments = pack([path])
        data = subdivisions(segments,8)
        before = membership(nets['repair'],points,unit)
        for key,net in nets.items():
            frame, = scores(dict(normal=net),path,x.double(),scale,ts)
            seam = contact(net,*data,unit)
            if frame['switches']!=seam['switches']:
                raise ArithmeticError('Changed switches.')
            for name in ('tag','gained_overlap','lost_overlap','switches'):
                del frame[name]
            change = compare(before,membership(net,points,unit))
            cov = coverage(net,points,scale)
            dual = overlap(net,points)
            dual['grid_outside'] = dual.pop('outside')
            rows.append(dict(split=split,tag=key,**frame,**seam,**cov,**change,**dual))
            print(split,key,frame['hard'],seam['failed'],cov['uncovered'],flush=True)
    table(dest/'readout.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--band',action='store_true')
    p.add_argument('--models',required=True)
    p.add_argument('--reference',required=True)
    run(arguments(parser=p))
