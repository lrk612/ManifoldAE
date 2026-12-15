"""Can frozen experts cover both sides of a chart collision with distinct labels?"""
import argparse
import math

import torch

from arc_access import alternatives
from arc_search import knots,pack,positions
from connected_fit import inputs
from corridor_eval import restore
from fiber_mine import mine
from pilot import OUT,save_state
from report import table
from scale_data import training
from step_eval import arguments


def compatible(good):
    """Two endpoints admit distinct labels iff both have a choice and their union has size >=2."""
    return good.any(2).all(1)&(good.any(1).sum(1)>=2)


def counts(scores,errors,k,domain=.5):
    if scores.shape!=errors.shape or scores.ndim!=4 or scores.shape[1]!=2:
        raise ValueError('Expected paired arcs with an error for every label.')
    if not torch.isfinite(scores).all() or not torch.isfinite(errors).all():
        raise ValueError('Nonfinite expert scores or errors.')
    gap = scores.amax(3,keepdim=True)-scores
    good = errors.amax(2)<=.05
    support = gap.amax(2)<domain
    own = torch.arange(scores.size(3),device=k.device)==k[:,None,None]
    stay = (own&good).any(2)
    alt = (~own&good).any(2)
    return dict(both_top=(scores[:,:,0].argmax(2)==k[:,None]).all(1),
                old_pair=stay.all(1),any_other=alt.any(1),
                missing_any=~good.any(2).all(1),
                replace_one=(stay&alt.flip(1)).any(1),
                distinct=compatible(good),live_distinct=compatible(good&support))


def evaluate(s,e,k,gap):
    rows = []
    for area,ix in [('root',slice(0,1)),('arc',slice(None))]:
        info = counts(s[:,:,ix],e[:,:,ix],k)
        for cut in (0.,.01,.05,.10):
            keep = gap>cut
            rows.append(dict(area=area,cutoff=cut,n=int(keep.sum()),
                             **{key:int((v&keep).sum()) for key,v in info.items()}))
    return rows


def samples(data,r):
    k,pair,t = r['k'],r['pair'],r['t']
    root = positions(data,pair,t)
    seg = knots(tuple(v[pair.flatten()] for v in data),4)
    return torch.cat([root[:,None],seg],1).view(len(k),2,6,-1)


@torch.no_grad()
def run(cfg):
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    base,_,x,scale,_,_ = inputs(cfg)
    net = restore(cfg,base,cfg.parent).double()
    buf = pack([p.to(x.device,torch.double) for p in training(cfg,x,tracks_only=True)])
    unit = scale/math.sqrt(x.size(1))
    r = mine(net,x.double(),buf,unit)
    p = samples(buf[2],r)
    s,e = [v.view(len(p),2,6,-1) for v in alternatives(net,p.flatten(0,1),unit)]
    rows = evaluate(s,e,r['k'],r['gap'])
    for v in rows:
        print(v,flush=True)
    table(folder/'options.csv',rows)
    save_state(folder/'bank.pth',dict(start=cfg.start,name=cfg.name,models=cfg.models,
               parent=cfg.parent,roots={k:v.cpu() for k,v in r.items()}))


def settings(p):
    p.add_argument('--models',required=True)
    p.add_argument('--parent',default='double_guard')
    return p


if __name__=='__main__':
    run(arguments(parser=settings(argparse.ArgumentParser(description=__doc__))))
