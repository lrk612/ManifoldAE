"""Hold the same pre-gate root observations fixed across all decoder and router fits."""
import argparse
import math

import torch

from arc_access import load_cache
from arc_orbit import evaluate_orbits
from arc_search import options,positions,tracks
from connected_fit import inputs
from pilot import OUT
from report import table
from scale_fit import build,identity


def archive(base,v,folder,split):
    meta = torch.load(OUT/folder/f'{split}.pth',map_location='cpu',weights_only=True)
    if meta['buffer']!=8. or meta['parts']!=(4 if split=='train' else 8):
        raise ValueError('Expected a wide training or evaluation screen.')
    return load_cache(OUT/folder,base,v,split)


def restore(base,v,folder,split):
    if split=='train':
        raise ValueError('Evaluation data only.')
    cache = torch.load(OUT/folder/f'{split}.pth',map_location='cpu',weights_only=True)
    x = v[0].double().flatten(0,1)
    if cache['digest']!=identity(base,x) or cache['split']!=split:
        raise ValueError('Root archive does not match fixed model and split.')
    return [p.to(x) for p in cache['sites']]


@torch.no_grad()
def run(cfg):
    if cfg.train:
        raise ValueError('Never integrate training trajectories to mine conflicts.')
    raw,_,x,scale,_,ds = inputs(cfg)
    base = build(raw,x,cfg.fit)['base'].double()
    unit = scale/math.sqrt(x.size(1))
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    rows = []
    for split,v in tracks(cfg,x,ds):
        packed,cache = archive(base,v,cfg.search,split)
        if cfg.name=='lorenz':
            _,log,points = evaluate_orbits(base,packed,cache,ds,split,unit)
        else:
            points = [positions(packed[2],a,t) for a,t in cache]
            log = [dict(expert=k,starts=len(p)//2,converged=len(p)//2,roots=len(p)//2,
                        code_gap_max=None,decoded_max=None,distance_min=None,distance_max=None)
                   for k,p in enumerate(points)]
        rows.extend(dict(split=split,**r) for r in log)
        print(split,[sum(r[f] for r in log) for f in ('starts','converged','roots')],flush=True)
        torch.save(dict(digest=identity(base,packed[0]),split=split,
                        sites=[p.detach().cpu().clone() for p in points]),dest/f'{split}.pth')
    table(dest/'sites.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--search',required=True)
    run(options(p))
