"""Increase the search resolution without retraining, then test fresh starts."""
import argparse
import math
import torch

from arc_access import load_cache
from arc_eval import compare,scores
from arc_gate import load
from arc_limits import ceilings
from arc_orbit import evaluate_orbits
from arc_search import options,tracks
from connected_fit import inputs
from pilot import OUT
from report import table
from scale_fit import build


@torch.no_grad()
def repeat(cfg):
    raw,_,x,scale,ts,ds = inputs(cfg)
    base = build(raw,x,cfg.fit)['base'].double()
    models = dict(base=base)
    for tag,folder in zip(('guard','slope'),cfg.weights):
        models[tag] = load(base,x,folder)[tag]
    unit = scale/math.sqrt(x.size(1))
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    counts,limits,checks,logs = [],[],[],[]
    for split,v in tracks(cfg,x,ds):
        folder = OUT/cfg.search
        meta = torch.load(folder/f'{split}.pth',map_location='cpu',weights_only=True)
        if meta['buffer']!=2. or meta['parts']!=8 or cfg.train:
            raise ValueError('Expected the eight-part test search.')
        packed,cache = load_cache(folder,base,v,split)
        obs = None
        if cfg.name=='lorenz':
            cache,log,obs = evaluate_orbits(base,packed,cache,ds,split,unit)
            logs.extend(dict(split=split,**r) for r in log)
        group = list(compare(models,packed,cache,unit,obs))
        counts.extend(dict(split=split,**r) for r in group)
        limits.extend(dict(split=split,**r) for r in ceilings(models,packed,cache,unit,obs))
        for tag in models:
            print(split,tag,*[sum(r[f] for r in group if r['tag']==tag)
                  for f in ('inside','owned','added','new_top')],flush=True)
        if cfg.name=='lorenz' and split!='20270530':
            for r in scores(cfg,models,v[0].double(),scale,x.double(),ts):
                checks.append(dict(split=split,**r))
                print(split,r['tag'],r['tie_fail'],r['tie'],r['soft'],flush=True)
    for key,batch in [('changes',counts),('bounds',limits),('scores',checks),('orbits',logs)]:
        if batch:
            table(dest/f'{key}.csv',batch)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',nargs=2,required=True)
    parser.add_argument('--search',required=True)
    repeat(options(parser))
