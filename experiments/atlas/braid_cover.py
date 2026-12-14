"""Protect windows that have an order before any local encoder update."""
import argparse
import math

import torch
from torch.nn.functional import normalize

from arc_search import pack
from braid_bank import build
from braid_geom import dot
from braid_loss import prepare,transverse
from connected_fit import inputs
from corridor_audit import track_ids
from corridor_eval import restore
from coverage_probe import checkpoint
from pilot import OUT
from report import table
from scale_data import training
from step_eval import arguments


def signed(w):
    """One reference direction on the original normal plane, fixed during training."""
    direction = normalize(w.mean(1),dim=1)
    return dot(w,direction[:,None]),direction


@torch.no_grad()
def assess(net,data,unit,all_windows):
    stats = []
    for i in torch.where(~all_windows['marked'])[0].split(768):
        block = {k:all_windows[k][i] for k in ('pair','k','axis','t')}
        group = prepare(net,data,dict(group=block,transform=all_windows['transform']),'group',unit)
        w = transverse(net,*group)
        s,_ = signed(w)
        positive = (s>0).all(1)
        ratio = (s/group[3].clamp_min(.0004)).amin(1)
        stats.append((i[positive],ratio[positive]))
    return tuple(map(torch.cat,zip(*stats)))


def subset(pool,index):
    return {k:pool[k][index].cpu() for k in ('pair','k','axis','t')}


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    base,_,x,scale,_,_ = inputs(cfg)
    net = restore(cfg,base,'band').double()
    prior = checkpoint(OUT/cfg.bank/'windows.pth')
    if (prior['name'],prior['start'],prior['models'])!=(cfg.name,cfg.start,cfg.models):
        raise ValueError('Different window source.')
    runs = [v.to(x.device,torch.double) for v in training(cfg,x,tracks_only=True)]
    buf = pack(runs)
    unit = scale/math.sqrt(x.size(1))
    pool = build(net,x.double(),buf,track_ids(runs)[buf[1]],unit,prior['width'],dense=True)
    pos = torch.where(pool['marked'])[0]
    for k,t in subset(pool,pos).items():
        torch.testing.assert_close(t,prior['bank']['latent'][k])
    idx,ratio = assess(net.float(),buf[2],unit,pool)
    if len(idx)<cfg.limit or not torch.isfinite(ratio).all():
        raise ValueError('Incomplete protective bank.')
    select = {'risk':ratio.argsort(stable=True)[:cfg.limit],
              'uniform':torch.randperm(len(idx),generator=torch.Generator().manual_seed(124))[:cfg.limit].to(idx)}
    bank = {key:subset(pool,idx[i]) for key,i in select.items()}
    # No root labels or later models enter the selection.
    torch.save(dict(name=cfg.name,start=cfg.start,models=cfg.models,bank=bank),dest/'guards.pth')
    rows = []
    for tag,i in select.items():
        score = ratio[i]
        rows.append(dict(tag=tag,n=len(i),total=len(pool['pair']),marked=len(pos),ordered=len(idx),
                         median=float(score.median()),p95=float(score.quantile(.95)),
                         inside=int((score<1.).sum())))
        print(rows[-1],flush=True)
    table(dest/'guards.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--bank',required=True)
    p.add_argument('--limit',type=int,default=16384)
    run(arguments(parser=p))
