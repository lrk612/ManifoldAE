"""Score moving charts, including fixed original switches and newly occupied roots."""
import argparse
import math

import torch

from arc_eval import scores
from arc_search import options,pack
from chart_boundary import branches
from chord_check import generation
from connected_fit import inputs
from landing_check import locations
from pilot import OUT
from readout_eval import splits
from receiver_audit import count_roots
from receiver_eval import verify_codes
from report import table
from scale_fit import build
from segment_calibrate import models
import segment_components
from segment_mine import load
from verify import encode


def member(net,x,pair):
    s = torch.cat([net.moe.gate(encode(net,v)) for v in x.split(512)])
    return s.amax(1)-s.gather(1,pair).amin(1)<.5


def paired(before,active,success):
    """Count losses even when a former switch is no longer shared."""
    if not (before.shape==active.shape==success.shape):
        raise ValueError('Mismatched overlap records.')
    good = active&success
    return dict(n=len(good),before=int(before.sum()),kept=int(active.sum()),
                lost_domain=int((before&~active).sum()),lost_landing=int((before&active&~success).sum()),
                gained=int((~before&good).sum()),after=int(good.sum()))


def replay(bank,run,unit):
    ref = bank['base']
    for part,x,i,j in locations(ref,run):
        # Decode once. All gates in this bank share the same frozen coordinate maps.
        use = i<j
        x = x[use]
        pair = torch.stack([i[use],j[use]],1)
        y = branches(ref,x,pair).flatten(0,1)
        accurate = (y-x.repeat_interleave(2,0)).norm(dim=1)*unit<=.05
        for tag,model in bank.items():
            inside = member(model,x,pair).repeat_interleave(2)
            success = member(model,y,pair.repeat_interleave(2,0))&accurate
            if tag=='base':
                if not inside.all():
                    raise ValueError('Original pair did not overlap.')
                before = success
            yield dict(part=part,tag=tag,**paired(before,inside,success))


@torch.no_grad()
def run(cfg):
    if cfg.train:
        raise ValueError('Use held-out trajectories.')
    raw,_,x,scale,ts,ds = inputs(cfg)
    base = build(raw,x,cfg.fit)['base'].double().eval()
    if cfg.selected:
        from segment_select import load as selected
        bank = selected(base,x,cfg.routes,cfg.calib)
    else:
        bank = models(base,x,cfg.routes,cfg.calib)
    verify_codes(bank,x[:128].double(),ts)
    folder = OUT/cfg.tag
    folder.mkdir(parents=True,exist_ok=False)
    if cfg.sample:
        bank = {k:m.float() for k,m in bank.items()}
        for seed in cfg.seeds:
            rows = generation(cfg,bank,ds,scale,ts,seed=seed)
            table(folder/f'{seed}.csv',[dict(seed=seed,**r) for r in rows])
        return
    unit = scale/math.sqrt(x.size(1))
    results = {}
    def save(key,items):
        results.setdefault(key,[]).extend(dict(split=split,**r) for r in items)
    for split,v in splits(cfg,ds):
        path = v.double()
        if cfg.roots:
            cache = load(cfg.roots,base,pack([path]),split)
            rows = [r for k,pts in enumerate(cache) for r in count_roots(bank,k,pts.to(path),unit)]
            save('roots',rows)
            for tag in bank:
                print(split,tag,*[sum(r[f] for r in rows if r['tag']==tag)
                                 for f in ('inside','removed','added','owned')],flush=True)
            save('components',segment_components.evaluate(bank,path))
        else:
            for r in scores(cfg,bank,path,scale,x.double(),ts):
                print(split,r['tag'],r['tie_fail'],r['tie'],r['shared_fail'],r['shared'],
                      r['secants'],round(r['soft'],7),flush=True)
                save('scores',[r])
            save('replay',replay(bank,path,unit))
    for key,rows in results.items():
        if rows:
            table(folder/f'{key}.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--routes',required=True)
    p.add_argument('--calib',required=True)
    p.add_argument('--roots')
    p.add_argument('--selected',action='store_true')
    run(options(p))
