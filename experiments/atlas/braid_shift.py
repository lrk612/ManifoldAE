"""Separate lost and new training crossings, including one-edge displacement controls."""
import argparse
import copy
import math

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
import torch

from arc_search import pack
from braid_eval import check
from connected_fit import inputs
from corridor_eval import restore
from coverage_probe import checkpoint
from pilot import OUT
from report import table
from scale_data import training
from separator_rank import contains,keys,mine
from step_eval import arguments


def adjacent(lost,gained,n):
    """How many disappeared edge pairs could match distinct new ones at offset <= 1?"""
    if not len(lost) or not len(gained):
        return 0
    if n<2 or len(gained.unique())!=len(gained) or len(lost.unique())!=len(lost):
        raise ValueError('Expect sets of distinct segment pairs.')
    k,i,j = lost//n//n,(lost//n)%n,lost%n
    step = torch.arange(-1,2,device=lost.device)
    # Valid left endpoints in independent trajectories are at least two indices apart.
    p = torch.stack([i,j],1)[:,None]+torch.cartesian_prod(step,step)[None]
    a,b = torch.where((p>=0).all(2)&(p<n).all(2)&(p[:,:,0]<p[:,:,1]))
    query = keys(k[a],p[a,b],n)
    order = gained.sort().values
    col = torch.searchsorted(order,query).clamp_max(len(order)-1)
    live = order[col]==query
    row,v = a[live].cpu().numpy(),col[live].cpu().numpy()
    graph = csr_matrix(([1]*len(row),(row,v)),shape=(len(lost),len(gained)))
    return int((maximum_bipartite_matching(graph,perm_type='column')>=0).sum())


def compare(before,after,selected,n):
    lost = before[~contains(after,before)]
    gained = after[~contains(before,after)]
    near = adjacent(lost,gained,n)
    return dict(n=len(selected),before=len(before),after=len(after),
                marked=int(contains(selected,before).sum()),remaining=int(contains(selected,after).sum()),
                eliminated=int(contains(selected,lost).sum()),lost=len(lost),new=len(gained),adjacent=near)


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    base,_,x,scale,_,_ = inputs(cfg)
    ref = copy.copy(cfg)
    ref.models = cfg.reference
    start = restore(ref,base,'band').double()
    raw = checkpoint(OUT/cfg.bank/'windows.pth')
    if (raw['name'],raw['start'],raw['models'])!=(cfg.name,cfg.start,cfg.reference):
        raise ValueError('Unexpected training windows.')
    buf = pack([t.to(x.device,torch.double) for t in training(cfg,x,tracks_only=True)])
    n = len(buf[0])
    unit = scale/math.sqrt(x.size(1))
    initial = mine(start,x.double(),buf,unit)
    rows = []
    for tag in ('band',*cfg.modes):
        net = start if tag=='band' else restore(cfg,base,tag).double()
        check(start,net)
        state = initial if tag=='band' else mine(net,x.double(),buf,unit)
        for key in ('latent','observed','latent_random'):
            info = raw['bank'][key]
            ids = buf[1]
            selected = keys(info['k'].to(ids),ids[info['pair'].to(ids)],n)
            delta = compare(initial['inside'],state['inside'],selected,n)
            rows.append(dict(tag=tag,subset=key,roots=state['count'],**delta))
        print(tag,state['count'],delta,flush=True)
    table(dest/'shift.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--reference',required=True)
    p.add_argument('--bank',required=True)
    p.add_argument('--modes',nargs='+',required=True)
    run(arguments(parser=p))
