"""Frozen-chart evaluation at the same points, pairs, ties and generation seeds."""
import copy
import math

import torch

from chart_boundary import probe
from chord_check import generation
from connected_fit import inputs
from junction import models
from landing_check import locations,measure
from latent_probe import normalize,count
from pilot import OUT
from report import table
from scale_eval import options,tests
from scale_fit import build
from spatial_fit import margins
from step_eval import same_cover,explicit
from verify import encode


def chart_data(variants,train,x):
    """All test pairs. Keep the same reference code scale for changes in the encoder."""
    ref = variants['base']
    values = torch.cat((train,x))
    h = torch.cat([encode(ref,u) for u in values.split(512)])
    mask = margins(ref,h)>0
    for k,e in enumerate(ref.moe.experts):
        idx = mask[:,k]
        pts = values[idx]
        n = int(idx[:len(train)].sum())
        feat = h[idx]
        anchor = normalize(pts[:n],e.encoder(feat[:n]))
        for tag,model in variants.items():
            expert = model.moe.experts[k]
            z = expert.encoder(feat[n:])
            y = model.autoencoder.decode(expert.decoder(z))
            yield dict(expert=k,tag=tag,train=n,test=len(y),**count(pts[n:],z,y,anchor))


def scores(variants,x,scale,ts):
    """Soft and Hard evaluation on every frame with fixed raw logits."""
    check = same_cover(variants,x[:256],ts)
    for tag,model in variants.items():
        values = []
        for pts in x.split(512):
            h = encode(model,pts)
            f,w = model.moe.expert_outputs(h)
            y = model.autoencoder.decode(f.flatten(0,1)).unflatten(0,w.shape)
            a = (w[:,:,None]*y).sum(1)
            b = y[torch.arange(len(pts),device=x.device),w.argmax(1)]
            values.append(torch.stack([(v-pts).square().mean(1) for v in (a,b)],1))
        soft,hard = torch.cat(values).mean(0).sqrt()*scale
        yield dict(tag=tag,n=len(x),soft=float(soft),hard=float(hard),soft_check=check[tag])


def evaluate(variants,train,scale,ts,paths):
    noisy = {t:explicit(m,train[:128],ts) for t,m in variants.items()}
    precise = copy.deepcopy(variants)
    for net in precise.values():
        net.double()
    ref = precise['base']
    unit = scale/train.size(1)**.5
    for split,track in paths:
        pts = track.flatten(0,1)
        for row in scores(variants,pts,scale,ts):
            yield 'scores',dict(split=split,noisy_check=noisy[row['tag']],**row)
        path = track.double()
        for mode,obs,i,j in locations(ref,path):
            for row in measure(precise,obs,i,j,unit):
                print(split,mode,row['tag'],row['all_fail'],row['all_lost'],flush=True)
                yield 'claims',dict(split=split,part=mode,**row)
        for row in probe(precise,path,scale):
            if row['policy']=='hermite':
                yield 'ties',dict(split=split,**row)
        for row in chart_data(precise,train.double(),pts.double()):
            yield 'charts',dict(split=split,**row)
        print('done',split,flush=True)


@torch.no_grad()
def run(cfg,builder=None):
    net,_,x,scale,ts,ds = inputs(cfg)
    ref = build(net,x,cfg.fit)['base']
    variants = models(ref) if builder is None else builder(cfg,ref,x)
    dest = OUT/cfg.tag
    if cfg.sample:
        dest.mkdir(exist_ok=True,parents=True)
        for seed in cfg.seeds:
            path = dest/f'{seed}.csv'
            if path.exists():
                raise FileExistsError(path)
            row = generation(cfg,variants,ds,scale,ts,seed=seed)
            table(path,[dict(seed=seed,**r) for r in row])
        return
    dest.mkdir(exist_ok=False,parents=True)
    logs = {}
    for key,row in evaluate(variants,x,scale,ts,tests(cfg,ds)):
        logs.setdefault(key,[]).append(row)
    for key,rows in logs.items():
        table(dest/f'{key}.csv',rows)


if __name__=='__main__':
    run(options(spatial=True))
