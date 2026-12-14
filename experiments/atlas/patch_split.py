"""Keep a common sample grid while allowing chart changes within a time edge."""
import argparse
import math

import torch

from arc_access import alternatives
from arc_gate import risk
from arc_search import knots,options,tracks
from connected_fit import inputs
from patch_cover import cover
from pilot import OUT
from receiver_sites import archive
from report import table
from scale_fit import build


def valid(net,sites,unit):
    scores,error = alternatives(net,sites,unit)
    if not torch.isfinite(error).all() or not torch.isfinite(scores).all():
        raise ValueError('Nonfinite candidates.')
    accurate = error<=.05
    gap = scores.amax(2,keepdim=True)-scores
    return torch.stack([accurate&(gap<7.48),accurate],-1)


def split(grid,ends,local,time,labels,parts):
    """Require all assigned cells to cover both grid endpoints and contained roots."""
    n,m,K = grid.shape
    if (parts<=0 or (m-1)%parts or ends.shape!=(local.numel(),K)
            or time.shape!=local.shape or not torch.isfinite(time).all()
            or not ((time>0)&(time<1)).all()):
        raise ValueError('Invalid crossing coordinates or grid.')
    step = (m-1)//parts
    # Adjacent cells share the boundary observation, even for different chart labels.
    choices = grid.unfold(1,step+1,step).all(-1).reshape(-1,K).contiguous()
    raw = time*parts
    if (raw==raw.floor()).any():
        raise ValueError('A root coincides with a subdivision boundary.')
    index = local*parts+raw.long()
    row,k = torch.where(~ends)
    choices[index.flatten()[row],k] = False
    parents = torch.arange(n,device=grid.device).repeat_interleave(parts)
    return choices,parents,torch.cat((index,labels[:,None]),1)


def isolated(grid,ends,local,labels):
    """Relaxation: every incident crossing site can choose a separate chart."""
    n,_,K = grid.shape
    choices = torch.cat((grid.any(-1).all(1)[:,None].expand(n,K),ends))
    parents = torch.cat((torch.arange(n,device=grid.device),local.flatten()))
    idx = n+torch.arange(local.numel(),device=grid.device).view_as(local)
    return choices,parents,torch.cat((idx,labels[:,None]),1)


@torch.no_grad()
def run(cfg):
    if not cfg.train or cfg.sample:
        raise ValueError('Only training trajectories.')
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    raw,_,x,scale,_,ds = inputs(cfg)
    net = build(raw,x,cfg.fit)['base'].double().eval().requires_grad_(False)
    unit = scale/math.sqrt(x.size(1))
    (_,v), = tracks(cfg,x,ds)
    packed,wide = archive(net,v,cfg.search,'train')
    sites,_,labels = risk(net,packed,wide)
    pair,time = [torch.cat([r[j] for r in wide]) for j in (0,1)]
    edges,local = torch.unique(pair,sorted=True,return_inverse=True)
    local = local.reshape_as(pair)
    # A single fine sampling pass shared by all tests. No data-dependent refinement.
    grid = torch.cat([valid(net,knots(tuple(x[b] for x in packed[2]),16),unit)
                      for b in edges.split(1024)])
    ends = valid(net,sites[:,None],unit)[:,0]
    rows = []
    for j,tag in enumerate(('bounded','unbounded')):
        g,e = grid[...,j],ends[...,j]
        for n in (1,4,16,0):
            args = split(g,e,local,time,labels,n) if n else isolated(g,e,local,labels)
            rec = cover(*(u.cpu().numpy() for u in args))
            rows.append(dict(tag=tag,parts=n,**rec))
            print(tag,n,rec,flush=True)
    table(folder/'split.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--search',required=True)
    run(options(p))
