"""Validate blind crossing counts per chart before pooling charts in each split."""
import argparse
from itertools import product
import math
from pathlib import Path

from arc_report import CASES,grid
from report import HERE,rows,table


KS = ('bursts','val_bursts')
LORENZ = ('20270725','20270801')
PARTS = dict(line=(1,8),hermite=(4,8,16),cubic=(4,8,16),quintic=(4,8,16),polished=(16,))
METHODS = [(name,n) for name,sizes in PARTS.items() for n in sizes]
COUNTS = ('gold','estimated','matched','roots','predicted','close')


def read(folder,name,keys,integers,metrics=()):
    data = rows(folder/(name+'.csv'))
    for r in data:
        if None in r or any(r.get(f) in (None,'') for f in (*keys.split(),*integers,*metrics)):
            raise ValueError(f'Malformed {name} row in {folder}.')
        for f in integers:
            r[f] = int(r[f])
        for f in metrics:
            r[f] = float(r[f])
    return data


def detector(folder,splits,K):
    keys = 'split stride method parts expert'
    data = read(folder,'detector',keys,('stride','parts','expert',*COUNTS))
    groups = list(product(splits,(1,2),METHODS))
    idx = grid(data,keys,((s,d,m,p,k) for s,d,(m,p) in groups for k in range(K)))
    for key,r in idx.items():
        s,d,m,p,k = key
        gold,estimated,matched,roots,predicted,close = (r[f] for f in COUNTS)
        # Each unshared pair consumes at least one root unavailable to a close match.
        limit = matched+min(roots-gold,predicted-estimated) if matched else 0
        if not (0<=gold<=roots and 0<=estimated<=predicted and bool(gold)==bool(roots)
                and bool(estimated)==bool(predicted) and 0<=matched<=min(gold,estimated)
                and 0<=close<=limit):
            raise ValueError(f'Impossible pair or root counts at {key}.')
        if any(r[f]!=idx[s,d,'line',1,k][f] for f in ('gold','roots')):
            raise ValueError(f'Changed reference at {key}.')
        if m=='polished' and any(r[f]>idx[s,d,'quintic',16,k][f] for f in ('estimated','predicted')):
            raise ValueError(f'Polishing added candidates at {key}.')
    for s,d,(m,p) in groups:
        totals = {f:sum(idx[s,d,m,p,k][f] for k in range(K)) for f in COUNTS}
        yield dict(split=s,stride=d,method=m,parts=p,**totals)


def hidden(folder,splits,n):
    keys = 'split method'
    metrics = ('rms','maximum','p95')
    data = read(folder,'hidden',keys,('n',),metrics)
    expected = list(product(splits,('line','hermite','cubic','quintic')))
    idx = grid(data,keys,expected)
    for s,m in expected:
        r = idx[s,m]
        rms,maximum,p95 = (r[f] for f in metrics)
        if not (r['n']==n and 0<=p95<=maximum<math.inf and 0<=rms<=maximum+1.e-12
                and maximum<=rms*math.sqrt(n)+1.e-12):
            raise ValueError(f'Invalid hidden-frame errors in {folder}, {s}, {m}.')
        yield dict(split=s,method=m,n=n,rms=rms,maximum=maximum,p95=p95)


def collect(root,dest):
    counts,errors,controls = [],[],{}
    for case,K in CASES.items():
        folder = root/'studyKM'/case
        splits,n = (KS,4280) if case.startswith('ks') else (LORENZ,9990)
        counts.extend(dict(case=case,**r) for r in detector(folder,splits,K))
        records = list(hidden(folder,splits,n))
        if controls.setdefault(splits,records)!=records:
            raise ValueError(f'Changed hidden-frame control in {case}.')
        errors.extend(dict(case=case,**r) for r in records)
    dest.mkdir(exist_ok=True,parents=True)
    table(dest/'jet_detector.csv',counts)
    table(dest/'jet_hidden.csv',errors)
    return counts,errors


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
