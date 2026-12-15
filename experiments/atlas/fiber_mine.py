"""Which training collisions are seen by the longitudinal alignment filter?"""
import argparse
import copy
import math

import torch

from arc_search import collect,pack,positions
from braid_eval import check
from connected_fit import inputs
from corridor_eval import restore
from coverage_probe import checkpoint
from pilot import OUT,save_state
from report import table
from scale_data import training
from separator_rank import contains,keys
from spatial_fit import margins
from step_eval import arguments
from verify import encode


def mine(net,x,buf,unit):
    obs,ids,data = buf
    cache,_ = collect(net,x,buf,unit,4,.5)
    blocks = []
    for k,(a,t) in enumerate(cache):
        if not len(a):
            continue
        a = a.to(ids)
        p = positions(data,a,t.to(obs))
        h = encode(net,p)
        ok = (margins(net,h)[:,k]>0).view(-1,2).all(1)
        who = ids.new_full((len(a),),k)
        code = keys(who,ids[a],len(obs))
        blocks.append((code[ok],who[ok],a[ok],t.to(obs)[ok],p.view(len(a),2,-1)[ok]))
    if not blocks:
        raise ValueError('No training candidates.')
    code,k,pair,t,q = map(torch.cat,zip(*blocks))
    return dict(code=code,k=k,pair=pair,t=t,gap=(q[:,0]-q[:,1]).norm(dim=1)*unit)


def audit(r,first,bank,ids,n):
    result = []
    for key in ('latent','observed','latent_random'):
        info = bank[key]
        selected = keys(info['k'].to(ids),ids[info['pair'].to(ids)],n)
        for cutoff in (0.,.01,.05,.1):
            before = first['code'][first['gap']>cutoff].unique()
            inside = r['code'][r['gap']>cutoff]
            after = inside.unique()
            result.append(dict(subset=key,cutoff=cutoff,roots=len(inside),unique=len(after),
                               hit=int(contains(selected,after).sum()),before=len(before),
                               lost=int((~contains(after,before)).sum()),
                               gained=int((~contains(before,after)).sum()),
                               worst=float(r['gap'].max()) if len(r['gap']) else 0.))
    return result


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    base,_,x,scale,_,_ = inputs(cfg)
    raw = checkpoint(OUT/cfg.bank/'windows.pth')
    if (raw['name'],raw['start'],raw['models'])!=(cfg.name,cfg.start,cfg.reference):
        raise ValueError('Unexpected training windows.')
    buf = pack([t.to(x.device,torch.double) for t in training(cfg,x,tracks_only=True)])
    unit = scale/math.sqrt(x.size(1))
    ref = copy.copy(cfg)
    ref.models = cfg.reference
    start = restore(ref,base,'band').double()
    first = mine(start,x.double(),buf,unit)
    save_state(dest/'roots.pth',dict(name=cfg.name,start=cfg.start,models=cfg.reference,
                                     roots={k:v.cpu() for k,v in first.items()}))
    rows = []
    for tag in ('band',*cfg.modes):
        net = start if tag=='band' else restore(cfg,base,tag).double()
        check(start,net)
        r = first if tag=='band' else mine(net,x.double(),buf,unit)
        batch = audit(r,first,raw['bank'],buf[1],len(buf[0]))
        rows.extend(dict(tag=tag,**v) for v in batch)
        print(tag,batch[3],flush=True)
    table(dest/'mining.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',required=True)
    p.add_argument('--bank',required=True)
    p.add_argument('--models',required=True)
    p.add_argument('--modes',nargs='+',default=['double'])
    run(arguments(parser=p))
