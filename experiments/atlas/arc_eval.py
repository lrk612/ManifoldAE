"""Paired routing comparisons on buffered intersections, actual switches and generation."""
import argparse
import copy
import math

import torch

from arc_access import load_cache
from arc_gate import load
from arc_search import options,positions,tracks
from chord_check import generation
from connected_fit import inputs
from held_pairs import check
from joint_eval import evaluate
from landing_check import locations,measure
from pilot import OUT
from report import table
from scale_fit import build
from step_eval import explicit
from transition_check import transition_check
from verify import encode,probabilities


def compare(models,packed,cache,unit,exact=None):
    """Changing the gate preserves every coordinate map, so every model sees the same roots."""
    base = models['base']
    for k,(pair,t) in enumerate(cache):
        p = positions(packed[2],pair,t) if exact is None else exact[k]
        if not len(p):
            continue
        h = encode(base,p)
        error = (base.autoencoder.decode(base.moe.experts[k](h)[0])-p).norm(dim=1)*unit
        good = (error<=.05).view(-1,2).all(1)
        distance = (p[::2]-p[1::2]).norm(dim=1)*unit
        scores = base.moe.gate(h)
        for tag,m in models.items():
            s = m.moe.gate(h)
            if not (((scores-s)>=-1.e-10)&((scores-s)<=2.+1.e-10)).all():
                raise ValueError('Routing correction exceeded the search buffer.')
            valid = (s.amax(1)-s[:,k]<.5).view(-1,2).all(1)
            owned = (s.argmax(1)==k).view(-1,2).all(1)
            if tag=='base':
                original,top = valid,owned
            yield dict(tag=tag,expert=k,total=len(t),inside=int(valid.sum()),
                       added=int((valid&~original).sum()),removed=int((~valid&original).sum()),
                       owned=int(owned.sum()),new_top=int((owned&~top).sum()),
                       lost_top=int((~owned&top).sum()),accurate=int((owned&good).sum()),
                       far=int((valid&(distance>.01)).sum()),top_far=int((owned&(distance>.01)).sum()),
                       max_distance=float(distance[valid].max()) if valid.any() else None)


def sanity(net,x):
    h = encode(net,x)
    p = probabilities(net.moe,net.moe.gate(h))
    y = torch.stack([net.autoencoder.decode(e(h)[0]) for e in net.moe.experts],1)
    pred,w = net(.99*x,x.new_full((len(x),1),.99))
    err = (pred-(y*p[...,None]).sum(1)).abs().max()
    torch.testing.assert_close(w[...,0],p)
    if not float(err)<1.e-5:
        raise ValueError('Soft reconstruction mismatch.')
    return float(err)


def scores(cfg,models,run,scale,x,ts):
    unit = scale/math.sqrt(x.size(1))
    pts = run.flatten(0,1)
    for row in evaluate(cfg.name,models,run,scale,x,2):
        tag = row['tag']
        model = models[tag]
        stats = transition_check(model,run,scale)
        if row['switches']!=stats.pop('switch_count'):
            raise ValueError('Inconsistent transition counts.')
        charts = list(check(model,x,pts))
        counts = dict(tie=0,tie_fail=0,shared=0,shared_fail=0)
        for part,u,i,j in locations(model,run):
            summary, = measure(dict(base=model),u,i,j,unit)
            counts[part] = summary['n']
            counts[part+'_fail'] = summary['all_fail']
        small = copy.deepcopy(model).float()
        yield dict(**row,**stats,**counts,fail=row['switches']-row['both'],
                   interrupted=row['switches']-counts['tie']//2,
                   secants=sum(r['test_bad'] for r in charts),
                   support=sum(r['test_support'] for r in charts),
                   overlap=sum(r['test_support'] for r in charts)-len(pts),
                   soft_check=sanity(small,pts[:128].float()),noisy_check=explicit(small,x[:128].float(),ts))


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    raw,_,x,scale,ts,ds = inputs(cfg)
    base = build(raw,x,cfg.fit)['base'].double()
    models = load(base,x,cfg.weights)
    unit = scale/math.sqrt(x.size(1))
    if cfg.sample:
        for model in models.values():
            model.float()
        for seed in cfg.seeds:
            rows = generation(cfg,models,ds,scale,ts,seed=seed)
            table(dest/f'{seed}.csv',[dict(seed=seed,**r) for r in rows])
            print(seed,[r['soft_w1'] for r in rows],flush=True)
        return
    results,checks,log = [],[],[]
    for split,v in tracks(cfg,x,ds):
        folder = OUT/cfg.search
        meta = torch.load(folder/f'{split}.pth',map_location='cpu',weights_only=True)
        if meta['buffer']<2.:
            raise ValueError('Search buffer too small.')
        packed,cache = load_cache(folder,base,v,split)
        def save(candidates,kind,exact=None):
            rows = list(compare(models,packed,candidates,unit,exact))
            for tag in models:
                group = [r for r in rows if r['tag']==tag]
                print(split,kind,tag,*[sum(r[k] for r in group)
                      for k in ('inside','added','owned','new_top','far')],flush=True)
            results.extend(dict(split=split,kind=kind,**r) for r in rows)
        save(cache,'hermite')
        if not cfg.train:
            if cfg.name=='lorenz':
                from arc_orbit import evaluate_orbits
                precise,records,obs = evaluate_orbits(base,packed,cache,ds,split,unit)
                log.extend(dict(split=split,**r) for r in records)
                save(precise,'ode',obs)
            for r in scores(cfg,models,v[0].double(),scale,x.double(),ts):
                print(split,r['tag'],r['tie_fail'],r['tie'],r['soft'],r['secants'],flush=True)
                checks.append(dict(split=split,**r))
    for name,rows in [('changes',results),('scores',checks),('orbits',log)]:
        if rows:
            table(dest/f'{name}.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',required=True)
    p.add_argument('--search')
    run(options(p))
