"""Evaluate the fitted models without any selection on the evaluation trajectories."""
import argparse
import copy

import torch

from chart_boundary import probe
from chord_check import generation
from connected_fit import inputs
from held_pairs import check
from joint_eval import evaluate
from pilot import OUT
from readout_eval import splits
from report import table
from scale_data import extra_ks
from scale_fit import build
from step_eval import arguments,explicit,same_cover
from transition_check import transition_check


def tests(cfg,ds):
    if cfg.name=='ks' and cfg.fresh:
        yield 'extra',extra_ks(cfg)
    else:
        for key,track in splits(cfg,ds):
            if key!='val_bursts':
                yield key,track


@torch.no_grad()
def run(cfg,prepare=None):
    dest = OUT/cfg.tag
    net,_,x,scale,ts,ds = inputs(cfg)
    models = build(net,x,cfg.fit)
    if prepare is None:
        models['initial'] = net
    else:
        models = prepare(cfg,models,x)
    if cfg.explain:
        from scale_decompose import decompose
        dest.mkdir(exist_ok=False,parents=True)
        details = []
        for split,tracks in tests(cfg,ds):
            for key in ('noise_cov','transfer','tangent','screen','screen_c1'):
                for r in decompose(models['base'],models[key],tracks):
                    details.append(dict(split=split,tag=key,**r))
        table(dest/'changes.csv',details)
        return
    if cfg.sample:
        dest.mkdir(exist_ok=True,parents=True)
        for seed in cfg.seeds:
            path = dest/f'{seed}.csv'
            if path.exists():
                raise FileExistsError(path)
            results = generation(cfg,models,ds,scale,ts,seed=seed)
            table(path,[dict(seed=seed,**r) for r in results])
            print(seed,[round(r['soft_w1'],6) for r in results],flush=True)
        return

    dest.mkdir(exist_ok=False,parents=True)
    d = net.moe.experts[0].decoder[0].in_features
    precise = copy.deepcopy(models)
    for model in precise.values():
        model.double()
    checks = {k:explicit(m,x[:128],ts) for k,m in models.items()}
    scores,charts,ties = [],[],[]
    for split,tracks in tests(cfg,ds):
        pts = tracks.flatten(0,1)
        clean = same_cover(models,pts[:256],ts)
        for row in evaluate(cfg.name,models,tracks,scale,x,d):
            tag = row['tag']
            stats = transition_check(models[tag],tracks,scale)
            if row['added'] or row['retained']!=row['fixed'] or row['switches']!=stats.pop('switch_count'):
                raise ValueError('Changed switch positions.')
            pairs = list(check(precise[tag],x.double(),pts.double()))
            charts.extend(dict(split=split,tag=tag,**r) for r in pairs)
            scores.append(dict(split=split,**row,**stats,fail=row['switches']-row['both'],
                               soft_check=clean[tag],noisy_check=checks[tag]))
            print(split,tag,sum(r['test_bad'] for r in pairs),scores[-1]['fail'],
                  row['soft'],stats['transition_c1_max'],flush=True)
        if row['switches']:
            ties.extend(dict(split=split,**r) for r in probe(precise,tracks.double(),scale))
    table(dest/'scores.csv',scores)
    table(dest/'charts.csv',charts)
    if ties:
        table(dest/'boundary.csv',ties)


def options(chord=False,spatial=False,*,audit=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fit')
    if chord:
        parser.add_argument('--precise',action='store_true')
    if spatial:
        parser.add_argument('--weights')
        parser.add_argument('--iterations',type=int,default=160)
    if audit:
        parser.add_argument('--check',choices=('training','overlap','double'))
    parser.add_argument('--fresh',action='store_true')
    parser.add_argument('--explain',action='store_true')
    return arguments(parser=parser)


if __name__=='__main__':
    run(options())
