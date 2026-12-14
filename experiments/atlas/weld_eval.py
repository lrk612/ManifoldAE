"""Paired evaluation with exactly the same chart coordinates, gate and sample noise."""
import argparse
import copy
import math

import torch

from arc_eval import sanity
from arc_search import tracks
from chord_check import generation
from landing_check import locations,measure
from pilot import OUT
from readout_eval import splits
from report import table
from step_eval import explicit
from trust_pairs import scan
from verify import encode,probabilities
from weld_contact import evaluate
from weld_fit import bank,config,restore,source


def reconstruct(models,x,unit,ts):
    log = {tag:[] for tag in models}
    for pts in x.split(512):
        for tag,net in models.items():
            h = encode(net,pts)
            raw = net.moe.gate(h)
            if tag=='base':
                ref,old = raw,h
            elif not (torch.equal(raw,ref) and torch.equal(h,old)):
                raise ValueError('Changed gate or encoder.')
            codes,features = [],[]
            for e in net.moe.experts:
                f,z = e(h)
                features.append(f)
                codes.append(z)
            if tag=='base':
                original = codes
            elif not all(torch.equal(a,b) for a,b in zip(original,codes)):
                raise ValueError('Changed expert codes.')
            y = net.autoencoder.decode(torch.stack(features,1).flatten(0,1)).unflatten(0,raw.shape)
            soft = (y*probabilities(net.moe,raw)[:,:,None]).sum(1)
            hard = y[torch.arange(len(pts),device=x.device),raw.argmax(1)]
            log[tag].append(torch.stack((soft-pts,hard-pts),1).norm(dim=2)*unit)
    for tag,net in models.items():
        errors = torch.cat(log[tag])
        if not torch.isfinite(errors).all():
            raise ValueError('Nonfinite prediction.')
        soft,hard = errors.square().mean(0).sqrt().tolist()
        small = copy.deepcopy(net).float()
        u = x[:128].float()
        yield dict(tag=tag,n=len(x),soft=soft,hard=hard,bad=int((errors[:,1]>.05).sum()),
                   soft_check=sanity(small,u),noisy_check=explicit(small,u,ts))


def pairs(models,x,unit):
    ref = models['base']
    h = encode(ref,x)
    s = torch.cat([ref.moe.gate(t) for t in h.split(512)])
    for k,expert in enumerate(ref.moe.experts):
        use = s.amax(1)-s[:,k]<.5
        if not use.any():
            continue
        u = x[use]
        z = expert.encoder(h[use])
        res = {}
        for tag,net in models.items():
            decoder = net.moe.experts[k].decoder
            res[tag] = torch.cat([net.autoencoder.decode(decoder(a)) for a in z.split(1024)])-u
        old = res['base'].norm(dim=1)*unit>.05
        for tag,(stats,_) in scan(u,res,limit=0).items():
            bad = res[tag].norm(dim=1)*unit>.05
            yield dict(tag=tag,expert=k,n=len(u),errors=int(bad.sum()),new_errors=int((bad&~old).sum()),
                       fixed=int((~bad&old).sum()),**stats)


@torch.no_grad()
def run(cfg):
    base,x,scale,ts,ds = source(cfg)
    maps = restore(base,x,cfg.maps)
    if cfg.extra:
        extra = restore(base,x,cfg.extra)
        if set(maps)&set(extra):
            raise ValueError('Duplicate decoder tag.')
        maps.update(extra)
    if cfg.tags:
        maps = {t:maps[t] for t in cfg.tags}
    models = bank(base,maps)
    unit = scale/math.sqrt(x.size(1))
    folder = OUT/cfg.tag
    folder.mkdir(parents=True,exist_ok=False)
    if cfg.train:
        (_,v), = tracks(cfg,x,ds)
        obs = torch.cat([u.double().flatten(0,1) for u in v])
        table(folder/'pairs.csv',list(pairs(models,obs,unit)))
        return
    if cfg.sample:
        for m in models.values():
            m.float()
        for seed in cfg.seeds:
            rows = generation(cfg,models,ds,scale,ts,seed=seed)
            table(folder/f'{seed}.csv',[dict(seed=seed,**r) for r in rows])
        return
    data = {}
    def save(key,items):
        data.setdefault(key,[]).extend(dict(split=split,**r) for r in items)
    for split,v in splits(cfg,ds):
        path = v.double()
        pts = path.flatten(0,1)
        if cfg.contact:
            rows = evaluate(models,path,unit,parts=8)
            save('contact',rows)
            for r in rows:
                print(split,r['tag'],r['failed'],round(r['gap_p95'],6),
                      round(r['velocity_p95'],6),round(r['chain_p95'],6),flush=True)
        else:
            save('pairs',pairs(models,pts,unit))
            save('scores',reconstruct(models,pts,unit,ts))
            for label,obs,i,j in locations(base,path):
                save('landing',[dict(part=label,**r) for r in measure(models,obs,i,j,unit)])
            print(split,[(r['tag'],round(r['soft'],7)) for r in data['scores'] if r['split']==split],
                  flush=True)
    for key,rows in data.items():
        table(folder/f'{key}.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contact',action='store_true')
    p.add_argument('--maps',required=True)
    p.add_argument('--extra')
    p.add_argument('--tags',nargs='+')
    run(config(p))
