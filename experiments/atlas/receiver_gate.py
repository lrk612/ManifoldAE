"""Update the gate after the receiver fit. The pre-gate coordinate maps stay frozen."""
import argparse
import math

import torch

from arc_access import alternatives,conflicts
from arc_gate import attach,optimize,risk
from arc_search import options,tracks
from connected_fit import inputs
from pilot import OUT
from receiver_fit import load_receivers,signature
from receiver_sites import archive
from report import table
from scale_fit import build


def train(cfg):
    if not cfg.train:
        raise ValueError('Gate training requires the training split.')
    folder = OUT/cfg.tag
    folder.mkdir(parents=True,exist_ok=False)
    source,_,x,scale,_,ds = inputs(cfg)
    unit = scale/math.sqrt(x.size(1))
    base = build(source,x,cfg.fit)['base'].eval().double().requires_grad_(False)
    nets = load_receivers(base,x,cfg.decoders)
    (_,v), = tracks(cfg,x,ds)
    packed,cache = archive(base,v,cfg.search,'train')
    points,ids,_ = packed
    all_roots = risk(base,packed,cache)
    gates,log = {},[]
    for tag,model in nets.items():
        group = conflicts(model,packed,cache,unit)
        if group is None:
            raise ValueError('Need in-domain training intersections.')
        s,e = alternatives(model,points[:,None],unit)
        data = points,s[:,0],e[:,0]
        params,row = optimize(data,group,all_roots,8.,True,cfg.steps,edges=ids,block=2048)
        gates[tag] = tuple(v.cpu() if torch.is_tensor(v) else v for v in params)
        log.append(dict(tag=tag,n=len(group[0]),sites=len(all_roots[2]),**row))
        print(log[-1],flush=True)
    torch.save(dict(signatures={t:signature(m,x) for t,m in nets.items()},gates=gates),folder/'gate.pth')
    table(folder/'gates.csv',log)


def models(cfg,x,base):
    nets = load_receivers(base,x,cfg.decoders)
    saved = torch.load(OUT/cfg.weights/'gate.pth',map_location='cpu',weights_only=True)
    if {t:signature(m,x) for t,m in nets.items()}!=saved['signatures']:
        raise ValueError('Changed source model or receiving functions.')
    params = saved['gates']
    # Fixed-gate controls distinguish decoder updates from changes in routing.
    result = dict(base=base,inverse=nets['target'],wide=attach(base,params['base'],limit=8.),
                  fixed=attach(nets['target'],params['base'],limit=8.))
    for key in ('target','control','frame'):
        result[key] = attach(nets[key],params[key],limit=8.)
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--search',required=True)
    p.add_argument('--decoders',required=True)
    p.add_argument('--steps',type=int,default=200)
    train(options(p))
