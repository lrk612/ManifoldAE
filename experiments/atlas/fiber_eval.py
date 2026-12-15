"""Compare frozen charts, their local inverse maps and both sampling modes."""
import argparse
import math

import torch

from arc_orbit import orbits
from arc_search import pack
from braid_eval import search_gate
from chord_check import generation
from connected_fit import inputs
from corridor_eval import coverage,restore
from fiber_fit import frozen,get,parameters
from fiber_witness import witness
from hinge_trace import classify,compare
from pact_members import compare as compare_masks,membership
from pilot import OUT
from readout_eval import agreement,splits
from report import table
from ribbon_score import scores
from segment_contact import contact,subdivisions
from step_eval import arguments,explicit
from step_overlap import overlap


def groups(cfg,base):
    for parent in cfg.parents:
        old = get(cfg,base,parent)
        models = dict(base=old)
        for arm in cfg.arms:
            key = parent+'_'+arm
            net = restore(cfg,base,key)
            frozen(old,net)
            models[key] = net
        yield parent,models


def measure(net,path,x,scale,ts,data,before,unit):
    # ribbon_score shares decoders within a call, hence exactly one model here.
    frame, = scores(dict(normal=net),path,x,scale,ts)
    seam = contact(net,*data,unit)
    if frame['switches']!=seam['switches']:
        raise ArithmeticError('Inconsistent switch counts.')
    for name in ('tag','gained_overlap','lost_overlap','switches'):
        del frame[name]
    obs = path.flatten(0,1)
    change = compare_masks(before,membership(net,obs,unit))
    if change['member_raw_lost'] or change['member_raw_gained']:
        raise ArithmeticError('Changed membership.')
    dual = overlap(net,obs)
    dual['grid_outside'] = dual.pop('outside')
    return dict(**frame,**seam,**coverage(net,obs,scale),**change,**dual)


@torch.no_grad()
def run(cfg):
    folder = OUT/cfg.tag
    folder.mkdir(parents=True,exist_ok=False)
    base,_,x,scale,ts,ds = inputs(cfg)
    bank = dict(groups(cfg,base))
    if cfg.sample:
        nets = {k:m for group in bank.values() for k,m in group.items() if k!='base'}
        rows = []
        for tag,m in nets.items():
            print(tag,explicit(m,x[:128],ts),flush=True)
        for seed in cfg.seeds:
            for row in generation(cfg,nets,ds,scale,ts,seed=seed):
                print(seed,row,flush=True)
                rows.append(dict(seed=seed,**row))
        table(folder/'samples.csv',rows)
        return

    for group in bank.values():
        for m in group.values():
            m.double()
    gate = search_gate(cfg,base,next(iter(bank.values()))['base'])
    x = x.double()
    unit = scale/math.sqrt(x.size(1))
    rows,traces = [],[]
    for split,path in splits(cfg,ds):
        path = path.double()
        buf = pack([path])
        data = subdivisions(buf[2],8)
        orbit = orbits(ds,split,*buf[:2]) if cfg.name=='lorenz' else None
        all_models = {}
        for parent,group in bank.items():
            before = membership(group['base'],buf[0],unit)
            checks = agreement(group,path,ts)
            roots = witness(group,gate,x,buf,unit,orbit,cfg.parts)
            for key,m in group.items():
                tag = parent if key=='base' else key
                all_models[tag] = m
                metrics = measure(m,path,x,scale,ts,data,before,unit)
                rows.append(dict(split=split,parent=parent,tag=tag,all_soft=checks[key],
                                 **roots[key],**metrics))
                print(split,tag,roots[key]['roots'],metrics['failed'],metrics['soft'],flush=True)
        states = classify(all_models,*data,unit)
        for parent in bank:
            for r in compare(states,parent):
                traces.append(dict(split=split,**r))
    table(folder/'readout.csv',rows)
    table(folder/'trace.csv',traces)


if __name__=='__main__':
    p = parameters(argparse.ArgumentParser(description=__doc__))
    p.add_argument('--models',required=True)
    p.add_argument('--search-gates',required=True)
    p.add_argument('--parts',type=int,default=4)
    p.add_argument('--arms',nargs='+',required=True)
    run(arguments(parser=p))
