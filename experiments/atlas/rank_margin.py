"""Necessary logit contrast and incompatible endpoint requests on training pairs."""
import argparse

import torch

from arc_search import knots,pack
from connected_fit import inputs
from corridor_eval import restore
from coverage_probe import checkpoint
from pilot import OUT
from rank_route import ARMS,lead,selected
from report import table
from scale_data import training
from step_eval import arguments
from verify import encode


def limits(s,labels):
    """Exact offset interval for a single pair, with all other logits held fixed."""
    n = len(s)
    if s.ndim!=4 or s.shape[1:3]!=(2,3) or labels.shape!=(n,2) or (labels[:,0]==labels[:,1]).any():
        raise ValueError('Expected two different owners and three samples on each side.')
    j,k = labels.unbind(1)
    def take(index):
        return s.gather(3,index[:,None,None,None].expand(-1,2,3,1))[...,0]
    delta = take(j)-take(k)
    # Even arbitrary offsets for *all* labels cannot change this contrast.
    contrast = delta[:,0].amin(1)-delta[:,1].amax(1)
    minus_j = s.scatter(3,j[:,None,None,None].expand(-1,2,3,1),-torch.inf)
    lower = .5-(take(j)[:,0]-minus_j[:,0].amax(2)).amin(1)
    upper = -delta[:,1].amax(1)-.5
    others = minus_j[:,1].scatter(2,k[:,None,None].expand(-1,3,1),-torch.inf)
    safe = (take(k)[:,1]-others.amax(2)>.5).all(1)
    bias = safe&(lower<upper)
    clear = bias&(lower<0)&(upper>0)
    return contrast,bias,clear


def conflicts(vertices,labels):
    """A disjoint set of contradictory requests gives a ceiling for any router."""
    if vertices.shape!=(len(labels),2) or labels.shape!=vertices.shape:
        raise ValueError('Mismatched edge IDs and labels.')
    seen = {}
    for i,(edges,owners) in enumerate(zip(vertices.tolist(),labels.tolist())):
        for v,k in zip(edges,owners):
            for p in (v,v+1):
                seen.setdefault(p,{}).setdefault(k,[]).append(i)
    used,affected = set(),set()
    for by_label in seen.values():
        if len(by_label)<2:
            continue
        a,b = list(by_label.values())[:2]
        for ids in by_label.values():
            affected.update(ids)
        # Use only two labels per vertex. Ignoring further conflicts is conservative.
        for i,j in zip([i for i in a if i not in used],[i for i in b if i not in used]):
            if i!=j and i not in used and j not in used:
                used.update((i,j))
    return len(affected),len(labels)-len(used)//2


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    base,_,x,_,_,_ = inputs(cfg)
    raw = checkpoint(OUT/cfg.bank/'selected.pth')
    if (raw['name'],raw['start'])!=(cfg.name,cfg.start):
        raise ValueError('Unmatched candidate bank.')
    bank = {k:v.to(x.device) for k,v in raw['bank'].items()}
    tracks = [p.to(x.device,torch.double) for p in training(cfg,x,tracks_only=True)]
    _,ids,edges = pack(tracks)
    points = knots(edges,2).to(x)
    model = restore(cfg,base,'start')
    h = torch.cat([encode(model,p) for p in points.flatten(0,1).split(1024)]).view(len(ids),3,-1)
    result = []
    for subset in ('high','random','low'):
        pair,labels = selected(bank,bank[subset])
        affected,ceiling = conflicts(ids[pair],labels)
        g = h[pair].flatten(0,2)
        for tag in ('start',*ARMS):
            model = restore(cfg,base,tag)
            s = model.moe.gate(g)
            delta,bias,clear = limits(s.double().view(len(pair),2,3,-1),labels)
            y = labels[:,:,None].expand(-1,-1,3).reshape(-1)
            direct = lead(s,y).view(-1,6).amin(1)>.5
            if not torch.equal(clear,direct) or (bias&(delta<=1)).any() or int(clear.sum())>ceiling:
                raise ArithmeticError('Inconsistent margin bound.')
            r = dict(tag=tag,subset=subset,n=len(pair),affected=affected,ceiling=ceiling,
                     correct=int((delta>0).sum()),contrast=int((delta>1).sum()),
                     bias=int(bias.sum()),clear=int(clear.sum()),median=float(delta.median()),
                     p90=float(delta.quantile(.9)))
            print(r,flush=True)
            result.append(r)
    table(dest/'margin.csv',result)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--bank',required=True)
    run(arguments(parser=p))
