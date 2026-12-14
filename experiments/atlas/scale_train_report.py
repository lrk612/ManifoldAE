"""Verify the two held-out blocks and recompute decoder scales from their sums."""
import argparse
from itertools import product
import math
from pathlib import Path

from domain_report import compare
from regression_report import CASES
from report import HERE,rows,table


FITS = ('noise_cov','transfer','tangent')
TAGS = ('noise_cov','tangent')
# Fitted observations, held-out frames and within-trajectory edges.
BLOCKS = {'ks':((2051,1970+646*21,1969+646*20),(2042,1969+647*21,1968+647*20)),
          'lorenz':((2508,16000,15992),(2492,16000,15992))}
FIELDS = dict(fit='tag expert n expanded centers switches alpha before after explained p05 '
                  'jet_points jet_c0 jet_c1',
              folds='tag fold fit expert sites dot square pairs old_bad new_bad added cap ties tie_cap need',
              scales='tag expert shared least screen cap need conflict')


def read(folder,key,**axes):
    data = {}
    for r in rows(folder/(key+'.csv')):
        if set(r)!=set(FIELDS[key].split()):
            raise ValueError(f'Unexpected {key} schema in {folder}.')
        idx = tuple(r[k] for k in axes)
        if idx in data or any(not math.isfinite(float(v)) or (k!='dot' and float(v)<0)
                              for k,v in r.items() if k!='tag'):
            raise ValueError(f'Duplicate or invalid {key} row {idx}.')
        data[idx] = r
    if set(data)!=set(product(*axes.values())):
        raise ValueError(f'Incomplete {key} in {folder}.')
    return data


def decision(group):
    energy = math.fsum(float(r['square']) for r in group)
    dot = math.fsum(float(r['dot']) for r in group)
    least = min(1.,max(0.,-dot/energy)) if energy else 0.
    cap = min(float(r[k]) for r in group for k in ('cap','tie_cap'))
    need = max(float(r['need']) for r in group)
    safe = cap*.999 if cap<1. or any(int(r['added']) for r in group) else 1.
    return dict(least=least,screen=min(safe,max(need,least)),cap=cap,need=need,conflict=int(need>safe))


def check_fold(r,block):
    size,frames,edges = block
    n,p,a,b,added,ties = (int(r[k]) for k in ('sites','pairs','old_bad','new_bad','added','ties'))
    cap,side,need = (float(r[k]) for k in ('cap','tie_cap','need'))
    if (int(r['fit'])!=size or n>frames or p!=n*(n-1)//2 or ties>edges
            or not max(0,b-a)<=added<=min(b,p-a) or max(cap,side,need)>1.
            or (not added and cap!=1.) or int(side<1.)+int(need>0.)>ties
            or (not n and float(r['square'])) or
            (not float(r['square']) and (float(r['dot']) or a!=b or added))):
        raise ValueError('Inconsistent held-out evidence or secant bounds.')


def collect(root,dest,reference=HERE/'results'):
    base = [r for r in rows(reference/'refit_fit.csv') if r['tag']=='raw_noise_cov']
    refs = {(r['case'],r['expert']):r for r in base}
    if len(refs)!=len(base):
        raise ValueError('Duplicate full-fit control.')
    out = {k:[] for k in FIELDS}
    support = {}
    for case,K in CASES.items():
        name = 'ks' if case.startswith('ks') else 'lorenz'
        folder = root/'studyBK'/case
        experts = tuple(map(str,range(K)))
        fit = read(folder,'fit',tag=FITS,expert=experts)
        folds = read(folder,'folds',tag=TAGS,fold=('0','1'),expert=experts)
        scales = read(folder,'scales',tag=TAGS,expert=experts)
        for i in experts:
            ref = refs.pop((case,i),None)
            if not ref or ref['study']!='BG' or ref['name']!=name or int(ref['K'])!=K or int(ref['d'])!=2:
                raise ValueError('Missing or mismatched full-fit control.')
            anchor = fit['noise_cov',i]
            for tag in FITS:
                r = fit[tag,i]
                compare(r,ref,'n expanded centers switches before explained p05',1.e-8)
                compare(r,anchor,'jet_points jet_c0 jet_c1',1.e-10)
                if (int(r['jet_points'])!=2*int(r['switches']) or float(r['alpha'])>1.
                        or (not int(r['switches']) and (float(r['jet_c0']) or float(r['jet_c1'])))):
                    raise ValueError('Inconsistent incoming chart derivatives or fit strength.')
                if not int(r['switches']):
                    compare(r,anchor,'alpha after',1.e-8)
            compare(anchor,ref,'alpha after',1.e-8)
            group = [folds['noise_cov',j,i] for j in ('0','1')]
            if (sum(int(r['sites']) for r in group)>int(ref['expanded'])
                    or sum(int(r['ties']) for r in group)>int(ref['switches'])):
                raise ValueError('Held-out cover exceeds the full training archive.')
        for j,block in zip(('0','1'),BLOCKS[name]):
            for i in experts:
                r = folds['noise_cov',j,i]
                # Both KS networks share the same gate. Only the decoder and coordinates differ.
                compare(r,support.setdefault((name,K,j,i),r),'sites pairs ties')
                for tag in TAGS:
                    q = folds[tag,j,i]
                    check_fold(q,block)
                    compare(q,r,'fit sites pairs old_bad ties')
            sides = [int(folds['noise_cov',j,i]['ties']) for i in experts]
            if (sum(int(folds['noise_cov',j,i]['sites']) for i in experts)<block[1]
                    or sum(sides)%2 or not 2*max(sides)<=sum(sides)<=2*block[2]):
                raise ValueError('Incomplete frame coverage or unpaired tie sides.')
        for tag in TAGS:
            shared = decision([r for r in folds.values() if r['tag']==tag])['screen']
            for i in experts:
                d = decision([folds[tag,j,i] for j in ('0','1')])
                compare(scales[tag,i],dict(shared=shared,**d),'shared least screen cap need conflict',1.e-10)
        for key,group in [('fit',fit),('folds',folds),('scales',scales)]:
            out[key].extend(dict(case=case,study='BK',name=name,K=K,d=2,**r) for r in group.values())
    if refs:
        raise ValueError('Unexpected full-fit controls.')
    dest.mkdir(parents=True,exist_ok=True)
    for key,batch in out.items():
        table(dest/f'scale_{key}.csv',batch)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--reference',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest,cfg.reference)
