"""Screen moving local encoders, recomputing all intersections for each one."""
import argparse
import copy
import math

import torch

from arc_orbit import orbits
from arc_search import pack
from braid_eval import check,search_gate
from connected_fit import inputs
from corridor_eval import restore
from fiber_correct import MODES
from fiber_eval import measure
from fiber_witness import witness
from hinge_trace import classify,compare
from pact_members import membership
from pilot import OUT
from report import table
from readout_eval import splits
from segment_contact import subdivisions
from step_eval import arguments


@torch.no_grad()
def run(cfg):
    folder = OUT/cfg.tag
    folder.mkdir(parents=True,exist_ok=False)
    base,_,x,scale,ts,ds = inputs(cfg)
    ref = copy.copy(cfg)
    ref.models = cfg.combined
    origin = restore(ref,base,'double').double()
    gate = search_gate(cfg,base,origin)
    models = dict(double=origin)
    for tag in cfg.modes:
        net = restore(cfg,base,tag).double()
        check(origin,net)
        for a,b in zip(origin.moe.experts,net.moe.experts):
            check(a.decoder,b.decoder)
        models[tag] = net
    unit = scale/math.sqrt(x.size(1))
    rows,traces = [],[]
    for split,path in splits(cfg,ds):
        path = path.double()
        buf = pack([path])
        data = subdivisions(buf[2],8)
        orbit = orbits(ds,split,*buf[:2]) if cfg.name=='lorenz' else None
        before = membership(origin,buf[0],unit)
        for key,net in models.items():
            roots = witness(dict(base=net),gate,x.double(),buf,unit,orbit,4)['base']
            metrics = measure(net,path,x.double(),scale,ts,data,before,unit)
            rows.append(dict(split=split,tag=key,**roots,**metrics))
            print(split,key,roots['roots'],roots['root_bound_bad'],metrics['failed'],flush=True)
        states = classify(models,*data,unit)
        traces.extend(dict(split=split,**r) for r in compare(states,'double'))
    table(folder/'readout.csv',rows)
    table(folder/'trace.csv',traces)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--combined',required=True)
    p.add_argument('--models',required=True)
    p.add_argument('--search-gates',required=True)
    p.add_argument('--modes',nargs='+',default=MODES,choices=MODES)
    run(arguments(parser=p))
