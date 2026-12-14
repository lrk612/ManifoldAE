"""Audit held-out root checks, matched receiver fits and budget-eight gate training."""
import argparse
from itertools import product
import math
from pathlib import Path

from arc_access_report import left_ids,search
from regression_report import CASES
from report import HERE,rows,table


TAGS = ('base','target','control','frame')
BUDGETS = (2.,4.,8.,16.)


def grid(path,keys,expected):
    data = rows(path)
    index = {tuple(f(r[k]) for k,f in keys):r for r in data}
    if len(index)!=len(data) or set(index)!=set(expected):
        raise ValueError(f'Incomplete or repeated records in {path}.')
    return index


def sites(folder,test,ks):
    index = grid(folder/'sites.csv',[('split',str),('expert',int)],test)
    for key,r in index.items():
        a,b,c = (int(r[k]) for k in ('starts','converged','roots'))
        limits = [r[k] for k in ('code_gap_max','decoded_max','distance_min','distance_max')]
        if not 0<=c<=b<=a==int(test[key]['roots']):
            raise ValueError(f'Inconsistent held-out search counts in {folder}, {key}.')
        if ks or not c:
            # KS retains the interpolated sites directly, without ODE refinement.
            if any(limits) or ks and not a==b==c:
                raise ValueError(f'Unexpected refinement in {folder}, {key}.')
        else:
            gap,decoded,lo,hi = map(float,limits)
            if not (0<=gap<1.e-10 and 0<=decoded<1.e-8 and 1.e-5<lo<=hi<math.inf):
                raise ValueError(f'Invalid refined sites in {folder}, {key}.')
    return index.values()


def pairing(folder,n,edges):
    r, = rows(folder/'match.csv')
    asked,pool,m,owner,fit = (int(r[k]) for k in ('requested','eligible','matched','owner_match','fit_match'))
    # A crossing can exclude two edges and their immediate neighbors.
    if (not 0<m<=asked<=n or not max(m,edges-6*n)<=pool<=edges
            or not 0<=min(owner,fit)<=max(owner,fit)<=m
            or not math.isclose(float(r['coverage']),m/asked,abs_tol=1.e-12,rel_tol=1.e-12)):
        raise ValueError(f'Inconsistent matched support in {folder}.')
    for k in ('cost','source_error','dest_error','length'):
        if not math.isfinite(float(r[k+'_smd'])) or not 0<=float(r[k+'_mae'])<math.inf:
            raise ValueError(f'Invalid matching diagnostic in {folder}, {k}.')
    return r


def fitting(folder,K,frames,m):
    index = grid(folder/'fit.csv',[('tag',str),('expert',int)],product(TAGS[1:],range(K)))
    for (tag,k),r in index.items():
        p,q,c,b,a = (int(r[f]) for f in ('points','primary','centers','before','after'))
        if (not 2<q<=frames or q!=int(index['frame',k]['primary'])
                or not 0<=min(b,a)<=max(b,a)<=p or not int(p>0)<=c<=min(96,(p+7)//8)
                or not 0<=float(r['shift'])<=float(r['max_shift'])<math.inf
                or not p and float(r['max_shift'])!=0):
            raise ValueError(f'Invalid receiver fit in {folder}, {tag}, chart {k}.')
        if tag!='frame' and (p%5 or p!=int(index['control',k]['points'])):
            raise ValueError(f'Unpaired receiver samples in {folder}, chart {k}.')
    for tag in TAGS[1:]:
        total = sum(int(index[tag,k]['points']) for k in range(K))
        if total!=(frames if tag=='frame' else 5*m):
            raise ValueError(f'Wrong sample count in {folder}, {tag}.')
    if sum(int(index['frame',k]['primary']) for k in range(K))<frames:
        raise ValueError(f'Missing primary support in {folder}.')
    return index.values()


def routing(folder,gates,n,roots):
    cover = grid(folder/'coverage.csv',[('tag',str),('budget',float)],product(TAGS,BUDGETS))
    routes = grid(gates/'gates.csv',[('tag',str)],product(TAGS))
    for tag in TAGS:
        prev = None
        for budget in BUDGETS:
            r = cover[tag,budget]
            p,e,a,t = (int(r[k]) for k in ('point','edge','affordable','targets'))
            if int(r['n'])!=n or not 0<=t<=a<=e<=p<=n:
                raise ValueError(f'Invalid coverage in {folder}, {tag}, budget {budget}.')
            if prev and (prev[:2]!=(p,e) or prev[2]>a or prev[3]>t):
                raise ValueError(f'Inconsistent budget sweep in {folder}, {tag}.')
            prev = p,e,a,t
        g = routes[tag,]
        t = int(cover[tag,8.]['targets'])
        if (int(g['n'])!=n or int(g['sites'])!=roots or int(g['targets'])!=t
                or not int(t>0)<=int(g['kernels'])<=t):
            raise ValueError(f'Inconsistent gate training in {gates}, {tag}.')
    return cover.values(),routes.values()


def collect(root,dest):
    out = {key:[] for key in ('search','sites','fit','match','coverage','routes')}
    for case,K in CASES.items():
        ks = case.startswith('ks')
        if ks:
            blocks = ((1,3939),(1303,21))
            test = dict(standard=left_ids((1,1313)),bursts=left_ids((428,21)))
        else:
            blocks = ((16,2000),)
            test = dict.fromkeys(('20270627','20270704'),left_ids((10,2000)))
        ids = left_ids(*blocks)
        frames = sum(r*l for r,l in blocks)
        train = search(root/'studyHF'/case,dict(train=ids),K,4)
        held = search(root/'studyHG'/case,test,K,8)
        n = sum(int(r['inside']) for r in train.values())
        roots = sum(int(r['roots']) for r in train.values())
        folder = root/'studyHI'/case
        pair = pairing(folder,n,len(ids))
        coverage,routes = routing(folder,root/'studyHJ'/case,n,roots)
        groups = dict(search=[*train.values(),*held.values()],sites=sites(root/'studyHH'/case,held,ks),
                      fit=fitting(folder,K,frames,int(pair['matched'])),match=[pair],
                      coverage=coverage,routes=routes)
        for key,data in groups.items():
            out[key].extend(dict(case=case,**r) for r in data)
    dest.mkdir(exist_ok=True,parents=True)
    for key,data in out.items():
        table(dest/f'receiver_{key}.csv',data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
