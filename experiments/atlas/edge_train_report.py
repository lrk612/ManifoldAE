"""Audit coordinate fits, time-edge neighborhoods and paired training windows."""
import argparse
from itertools import product
import math
from pathlib import Path

from arc_report import CASES,grid,paired
from report import HERE,rows,table


FIT = ('point','reach','span')
FLOW = ('motion','faith','blend','ambient')
INNER = ('fence','inner','guided')


def integers(r,fields):
    return tuple(int(r[k]) for k in fields.split())


def check_fit(r,ref,fields,metrics,n,limit):
    before,after,lost,kernels = integers(r,'before after lost kernels')
    if (any(r[k]!=ref[k] for k in fields.split())
            or not all(0<=float(r[k])<math.inf for k in metrics.split())
            or not 0<=lost<=n-before or not 0<=after-lost<=before
            or not 0<kernels<=min(192,limit)):
        raise ValueError(f'Invalid fit for {r["tag"]}, chart {r["expert"]}.')


def flows(first,second,experts,frames,edges):
    for data,tags in ((first,FLOW),(second,INNER)):
        grid(data,'expert tag',product(experts,tags))
    data = first+second
    ref = {r['expert']:r for r in first if r['tag']=='motion'}
    if sum(int(r['frames']) for r in ref.values())<frames:
        raise ValueError('Original chart supports do not cover the training frames.')
    for r in data:
        n,e,p = integers(r,'frames edges pairs')
        check_fit(r,ref[r['expert']],'frames edges pairs kernels before rms speed variation ambient',
                  'rms updated drift speed moved_speed variation moved_variation ambient moved_ambient',n,n)
        # An edge excludes itself and at most two neighbors sharing an endpoint.
        old,new,drift = (float(r[k]) for k in ('rms','updated','drift'))
        if not (0<n<=frames and max(0,edges-2*(frames-n))<=e<=min(n-1,edges)
                and e*min(8,max(0,e-3))<=p<=e*min(8,max(0,e-1))
                and abs(old-new)-1.e-12<=drift<=old+new+1.e-12):
            raise ValueError('Invalid time-edge neighborhood or reconstruction drift.')
    return data,ref


def fits(data,roots,ref):
    active = [k for k,n in roots.items() if n]
    index = grid(data,'expert tag',product(active,FIT))
    for (k,t),r in index.items():
        n,e,b = integers(r,'n edges before')
        check_fit(r,index[k,'point'],'kernels depth margin','depth margin drift deficit',n,2*roots[k])
        m,h,s,c = integers(r,'moved hit separated clear')
        if not ((n,e,b)==integers(ref[k],'frames edges before')
                and int(r['roots'])==roots[k] and float(r['margin'])>1.e-6
                and 0<=c<=min(h,s)<=max(h,s)<=m<=roots[k]):
            raise ValueError(f'Invalid separation counts for {t}, chart {k}.')
    return data


def windows(first,second,third,roots):
    data = []
    for group,tags in ((first,FIT),(second,FLOW),(third,INNER)):
        grid(group,'expert tag span',product(roots,('base',*tags),('1','3')))
        data = paired(data,group) if data else group
    ref = {(r['expert'],r['span']):r for r in first if r['tag']=='base'}
    for r in data:
        k,span = r['expert'],r['span']
        base,short = ref[k,span],ref[k,'1']
        keys = 'roots n available support separated base_invalid'
        total,n,a,s,d,bi = integers(r,keys)
        if not (integers(base,keys)==(total,n,a,s,d,bi) and total==roots[k]
                and 0<=d<=s<=a<=n<=total and bool(n)==bool(total)
                and n==int(short['n'])==int(short['available']) and s<=int(short['support'])):
            raise ValueError(f'Mismatched window support for chart {k}, span {span}.')
        v,i,ni,missing = integers(r,'valid invalid new_invalid before_invalid')
        b,u,stable,kept,lost,added = integers(r,'before after stable kept lost added')
        # Only jointly valid windows can change degree. Excluded old positives
        # remain in before_invalid and must not be counted as losses.
        if not (v+i==d and max(bi,ni)<=i<=bi+ni and 0<=missing<=i-bi
                and b+missing==int(base['before']) and b==kept+lost and u==kept+added
                and 0<=stable<=kept and min(lost,added)>=0 and kept+lost+added<=v):
            raise ValueError(f'Invalid degree accounting for chart {k}, span {span}.')
        if r['tag']=='base' and not (bi==ni==i and stable==b==u and lost==added==0):
            raise ValueError('Baseline windows must be unchanged.')
    return data


def collect(root,dest):
    out = dict(fit=[],flow=[],windows=[])
    for case,K in CASES.items():
        def get(job,key):
            return rows(root/('study'+job)/case/(key+'.csv'))
        experts = [str(k) for k in range(K)]
        base = [r for r in get('IE','roots') if r['tag']=='base']
        grid(base,'split expert',product(('train',),experts))
        roots = {r['expert']:int(r['inside']) for r in base}
        if any(not 0<=int(r['n'])==int(r['inside'])<=int(r['verified']) for r in base):
            raise ValueError('Inconsistent training intersection reference.')
        frames,edges = (3939+1303*21,3938+1303*20) if case.startswith('ks') else (32000,31984)
        flow,ref = flows(get('IF','flow'),get('IM','flow'),experts,frames,edges)
        fit = fits(get('IA','fit'),roots,ref)
        audit = windows(get('IK','windows'),get('IL','windows'),get('IQ','windows'),roots)
        for key,data in (('fit',fit),('flow',flow),('windows',audit)):
            out[key].extend(dict(case=case,**r) for r in data)
    dest.mkdir(exist_ok=True,parents=True)
    for key,data in out.items():
        table(dest/f'edge_{key}.csv',data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
