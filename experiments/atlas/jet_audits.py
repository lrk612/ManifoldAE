"""Check each chart's fitted errors against replay before pooling chart supports."""
import argparse
from itertools import product
import math
from pathlib import Path

from arc_report import CASES,grid
from report import HERE,rows,table
from trust_summary import COUNTS,KS,METRICS,TOL,check


LORENZ = ('20270808','20270815')
MAIN = ('base','field','tangent','coupled','anchor')
PLANE = ('base','cross','plane','plane_anchor')
CONTROLS = (*MAIN,'inner','guided')
FIT_COUNTS = ('degree','points','edges','neighbors')
FIT_METRICS = ('change','drift','error','variation','speed','observed','tangent')


def read(path,keys,counts,metrics,expected):
    data = rows(path)
    fields = set((*keys.split(),*counts,*metrics))
    for r in data:
        if set(r)!=fields or None in r.values():
            raise ValueError(f'Incomplete or unexpected fields in {path}.')
        for f in ('expert',*counts):
            r[f] = int(r[f])
        for f in metrics:
            r[f] = float(r[f])
        if not all(0<=r[f]<math.inf for f in (*counts,*metrics)):
            raise ValueError(f'Invalid counts or errors in {path}.')
    return grid(data,keys,expected)


def replay(root,case,K,splits,jobs):
    index = {}
    for job,tags in zip(jobs,(CONTROLS,PLANE)):
        path = root/('study'+job)/case/'audit.csv'
        block = read(path,'split expert tag',COUNTS,METRICS,product(splits,range(K),tags))
        for key,r in block.items():
            if key in index and index[key]!=r:
                raise ValueError(f'Changed replay reference at {case}, {key}.')
            check(r,block[r['split'],r['expert'],'base'])
            index[key] = r
    return index


def pooled(case,K,index,splits):
    for split,tag in product(splits,(*CONTROLS,*PLANE[1:])):
        group = [index[split,k,tag] for k in range(K)]
        totals = {f:sum(r[f] for r in group) for f in COUNTS}
        if not totals['points']:
            raise ValueError(f'No chart support at {case}, {split}.')
        def rms(field):
            return math.sqrt(math.fsum(r['points']*r[field]**2 for r in group)/totals['points'])
        worse = sum(r['rms']>index[split,r['expert'],'base']['rms']+TOL for r in group)
        yield dict(case=case,split=split,tag=tag,**totals,rms=rms('rms'),
                   maximum=max(r['maximum'] for r in group),drift=rms('drift'),
                   worse=worse,active=sum(r['points']>0 for r in group))


def fits(root,case,K,train):
    for job,degree,tags in [('KB',5,MAIN),('KC',1,MAIN),('KN',5,PLANE)]:
        path = root/('study'+job)/case/'jet.csv'
        counts,metrics = FIT_COUNTS,FIT_METRICS
        fixed = ('points','edges','neighbors','observed')
        if job=='KN':
            counts,metrics = (*counts,'valid'),(*metrics,'cross','share')
            fixed += ('valid','share')
        index = read(path,'expert tag',counts,metrics,product(range(K),tags))
        if job=='KB':
            original = index
        for k,tag in product(range(K),tags):
            r,base = index[k,tag],index[k,'base']
            where = (case,job,k,tag)
            n = r['edges']
            if not (r['degree']==degree and 0<n<r['points'] and r['neighbors']<=n*min(8,n-1)
                    and all(r[f]==base[f] for f in fixed)
                    and abs(r['error']-base['error'])-TOL<=r['drift']<=r['error']+base['error']+TOL):
                raise ValueError(f'Invalid fit statistics at {where}.')
            if tag=='base' and (r['change'] or r['drift']):
                raise ValueError(f'Nonzero reference displacement at {where}.')
            if job=='KN':
                # The transverse fit uses the same degree-five midpoints as KB.
                if tag=='base' and any(abs(r[f]-original[k,tag][f])>TOL
                                       for f in (*FIT_COUNTS,*FIT_METRICS)):
                    raise ValueError(f'Changed degree-five reference at {where}.')
                if not (r['valid']<=n and r['share']<=r['valid']/n+TOL
                        and bool(r['valid'])==bool(r['share'])):
                    raise ValueError(f'Invalid transverse support at {where}.')
            else:
                r.update(cross='',share='',valid='')
            # KC shares the observed frames and base, but its updates were not replayed.
            ref = train['train',k,'base' if job=='KC' else tag]
            if r['points']!=ref['points'] or ((job!='KC' or tag=='base') and (
                    abs(r['error']-ref['rms'])>TOL or abs(r['drift']-ref['drift'])>TOL)):
                raise ValueError(f'Fit and training replay disagree at {where}.')
            yield dict(case=case,job=job,**r)


def collect(root,dest):
    audit_rows,fit_rows = [],[]
    for case,K in CASES.items():
        tests = KS if case.startswith('ks') else LORENZ
        train = replay(root,case,K,('train',),('KJ','KU'))
        held = replay(root,case,K,tests,('KF','KQ'))
        fit_rows.extend(fits(root,case,K,train))
        audit_rows.extend(pooled(case,K,train,('train',)))
        audit_rows.extend(pooled(case,K,held,tests))
    dest.mkdir(parents=True,exist_ok=True)
    table(dest/'jet_audit.csv',audit_rows)
    table(dest/'jet_fit.csv',fit_rows)
    return audit_rows,fit_rows


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
