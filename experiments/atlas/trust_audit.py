"""Replay nonlinear chart predictions and count both directions of status changes."""
import argparse
import math

import torch

from arc_search import tracks
from edge_eval import config,setup
from edge_fit import load
from readout_eval import splits
from report import table
from trust_pairs import scan
from verify import encode


def fixed_support(bank,x):
    """Check actual features and logits before using the reference domain for all models."""
    base = bank['base']
    features,domains = [],[]
    for p in x.split(512):
        h = encode(base,p)
        scores = base.moe.gate(h)
        if not torch.isfinite(scores).all() or not torch.isfinite(h).all():
            raise ValueError('Invalid reference features or gate.')
        for tag,net in bank.items():
            if tag=='base':
                continue
            u = encode(net,p)
            if not torch.equal(u,h) or not torch.equal(net.moe.gate(u),scores):
                raise ValueError(f'Changed features or gate in {tag}.')
        features.append(h)
        domains.append(scores.amax(1,keepdim=True)-scores<.5)
    return torch.cat(features),torch.cat(domains)


def chart(x,h,k,bank,unit):
    residuals = {}
    for tag,net in bank.items():
        expert = net.moe.experts[k]
        # Preserve row identity, even across different tracks and for repeated inputs.
        r = torch.empty_like(x)
        for start in range(0,len(x),512):
            sl = slice(start,start+512)
            r[sl] = net.autoencoder.decode(expert(h[sl])[0])-x[sl]
        if not torch.isfinite(r).all():
            raise ValueError(f'Nonfinite residuals in {tag}, chart {k}.')
        residuals[tag] = r
    if len(x)>1:
        counts = {t:r for t,(r,_) in scan(x,residuals,limit=0).items()}
    else:
        counts = {t:dict(pairs=0,before=0,after=0,lost=0,rescued=0) for t in bank}
    old = residuals['base']
    before = old.norm(dim=1)*unit>.05
    for tag,r in residuals.items():
        error = r.norm(dim=1)*unit
        after = error>.05
        yield dict(expert=k,tag=tag,points=len(x),point_before=int(before.sum()),
                   point_after=int(after.sum()),point_lost=int((~before&after).sum()),
                   point_rescued=int((before&~after).sum()),
                   rms=float(error.square().mean().sqrt()) if len(x) else 0.,
                   maximum=float(error.max()) if len(x) else 0.,
                   drift=float((r-old).norm()*unit/math.sqrt(len(x))) if len(x) else 0.,
                   **counts[tag])


def observations(cfg,x,ds):
    if cfg.train:
        (name,paths), = tracks(cfg,x,ds)
        yield name,torch.cat([v.flatten(0,1) for v in paths]).double()
    else:
        for name,v in splits(cfg,ds):
            yield name,v.flatten(0,1).double()


@torch.no_grad()
def run(cfg):
    if cfg.sample:
        raise ValueError('Audit observed frames only.')
    folder,bank,x,scale,_,ds = setup(cfg)
    if cfg.original:
        original = load(bank['base'],x,cfg.original,('inner','guided'))
        for tag in ('inner','guided'):
            if tag in bank:
                raise ValueError(f'Duplicate control {tag}.')
            bank[tag] = original[tag]
    unit = scale/math.sqrt(x.size(1))
    records = []
    for split,obs in observations(cfg,x,ds):
        h,support = fixed_support(bank,obs)
        for k,take in enumerate(support.T):
            for r in chart(obs[take],h[take],k,bank,unit):
                records.append(dict(split=split,**r))
        for tag in bank:
            group = [r for r in records if r['split']==split and r['tag']==tag]
            print(split,tag,*[sum(r[f] for r in group) for f in
                  ('point_lost','point_rescued','lost','rescued')],flush=True)
    table(folder/'audit.csv',records)
    if cfg.train and any(r['tag'].startswith(('safe','project','ray')) and
                         (r['point_lost'] or r['lost']) for r in records):
        raise ArithmeticError('Lost protected training points or secants. See audit.csv.')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original',help='Original inner and guided controls.')
    run(config(p))
