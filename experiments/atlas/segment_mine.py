"""Mine training conflicts from observed frames. Keep validation paths independent."""
import math

import torch

from arc_orbit import evaluate_orbits
from arc_search import collect,options,pack,positions,tracks
from connected_fit import inputs
from jet_detect import refine,search
from jet_paths import stencil
from pilot import OUT
from readout_eval import splits
from report import table
from scale_fit import build,identity


def digest(base,packed):
    # Two different time segmentations of the same points are not interchangeable.
    return (identity(base,packed[0]),packed[1].cpu())


def check(data,base,packed,split):
    sig,edges = digest(base,packed)
    if (data['split']!=split or data['digest']!=sig or not torch.equal(data['edges'],edges)
            or len(data['cache'])!=len(base.moe.experts)):
        raise ValueError('Different chart, trajectory or time split.')


def load(folder,base,packed,split):
    data = torch.load(OUT/folder/f'{split}.pth',map_location='cpu',weights_only=True)
    check(data,base,packed,split)
    return data['cache']


def training(net,packed,unit,parts):
    coeff = stencil(*packed[:2],5)
    for k,pair,t in search(net,packed,coeff,parts,unit):
        ij,ts = refine(net,k,coeff,pair,t,unit)
        yield (ij.cpu(),ts.cpu()),dict(expert=k,starts=len(pair),roots=len(ij))


def held(net,packed,x,unit,cfg,ds,split):
    # Fixed encoders. A common search covers the full allowed difference in scores.
    cache,info = collect(net,x,packed,unit,cfg.parts,8.)
    cache = [(p.to(packed[1]),t.to(x)) for p,t in cache]
    if cfg.name=='lorenz':
        cache,_,points = evaluate_orbits(net,packed,cache,ds,split,unit)
    else:
        points = [positions(packed[2],ij,t) if len(t) else x[:0] for ij,t in cache]
    for k,(site,row) in enumerate(zip(points,info)):
        yield site.cpu(),dict(expert=k,starts=row['starts'],roots=len(site)//2)


@torch.no_grad()
def run(cfg):
    if cfg.parts not in (4,8,16) or cfg.sample:
        raise ValueError('Use 4, 8 or 16 subdivisions for screening.')
    raw,_,x,scale,_,ds = inputs(cfg)
    base = build(raw,x,cfg.fit)['base'].double().eval()
    unit = scale/math.sqrt(x.size(1))
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    runs = tracks(cfg,x,ds) if cfg.train else ((s,[v]) for s,v in splits(cfg,ds))
    rows = []
    for split,v in runs:
        packed = pack([u.double() for u in v])
        if cfg.train:
            result = training(base,packed,unit,cfg.parts)
        else:
            result = held(base,packed,x.double(),unit,cfg,ds,split)
        cache = []
        for item,row in result:
            cache.append(item)
            rows.append(dict(split=split,parts=cfg.parts,**row))
            print(split,row,flush=True)
        sig,edges = digest(base,packed)
        torch.save(dict(split=split,parts=cfg.parts,cache=cache,digest=sig,edges=edges),
                   folder/f'{split}.pth')
    table(folder/'mined.csv',rows)


if __name__=='__main__':
    run(options())
