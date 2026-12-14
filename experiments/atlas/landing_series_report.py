"""Audit transferred chart corrections on the eleven fixed time-series splits."""
import argparse
from itertools import product
import math
from pathlib import Path

from domain_report import compare
import observed_transfer_report as transfer
from report import HERE,rows,table
from step_report import paired


NAMES = tuple(n for n in transfer.NAMES if n not in transfer.FIELDS)
TAGS = ('base','shield','push')
FIT = set(('tag expert n near risk step bound iterations change pairs old_bad bad added_bad '
           'old_errors errors added_errors old_out outside lost rescued').split())


def fits(path,sites):
    # Empty experts have a guard entry, but no measured correction.
    data = rows(path)
    index = {(r['expert'],r['tag']):r for r in data}
    expected = set(product((k for k,n in sites.items() if n),TAGS[1:]))
    if len(data)!=len(index) or set(index)!=expected:
        raise ValueError(f'Missing, repeated or inactive chart in {path}.')
    for (k,tag),r in index.items():
        if r.keys()!=FIT or any(not 0<=float(r[a])<math.inf for a in FIT-{'tag'}):
            raise ValueError(f'Invalid training record in {path}.')
        n,m = int(r['n']),int(r['pairs'])
        if (n!=sites[k] or m>n*(n-1)//2 or int(r['iterations'])>16
                or float(r['step'])>1. or float(r['bound'])>.50000001
                or int(r['near'])>min(150000,m) or int(r['risk'])>m):
            raise ValueError(f'Invalid step or training denominator in {path}.')
        compare(r,index[k,'shield'],'n near pairs old_bad old_errors old_out',0.)
        # A drop in total violations does not rule out new failures elsewhere.
        for key,total in [('bad',m),('errors',n)]:
            old,new,added = (int(r[p+key]) for p in ('old_','','added_'))
            if not max(0,new-old)<=added<=min(new,total-old):
                raise ValueError(f'Invalid {key} changes in {path}.')
        old,new,lost,fixed = (int(r[a]) for a in ('old_out','outside','lost','rescued'))
        # Each shared site can have several target experts, including its source.
        if new!=old+lost-fixed or fixed>old or old+lost>n*len(sites):
            raise ValueError(f'Invalid domain changes in {path}.')
    return data


def collect(root,dest,reference=HERE/'results'):
    controls = [r for r in rows(reference/'observed_transfer.csv')
                if r['tag']=='relative' and r['name'] in NAMES]
    refs = {r['name']:r for r in controls}
    training = [r for r in rows(reference/'observed_guard.csv') if r['name'] in NAMES]
    original = {(r['name'],r['expert']):r for r in training}
    if set(refs)!=set(NAMES) or len(controls)!=11 or len(training)!=len(original):
        raise ValueError('Incomplete or duplicate time-series references.')
    scores,records,guards = [],[],[]
    for name in NAMES:
        folder = root/'studyFW'/name
        batch,log = rows(folder/'scores.csv'),rows(folder/'guard.csv')
        ref = refs[name]
        keys = ref.keys()-{'soft_nrmse','hard_nrmse'}
        paired(batch,TAGS,transfer.FIXED)
        for r in batch:
            if r.keys()!=keys or r['name']!=name or r['group']!=ref['group']:
                raise ValueError(f'Changed system, group or score schema in {folder}.')
            transfer.score(r)
            if r['tag']=='base':
                compare(dict(r,tag='relative'),ref,' '.join(keys),2.e-6)
            scores.append(r)
        transfer.guard(log,int(ref['K']),8192)
        for r in log:
            old = original.pop((name,r['expert']))
            if r.keys()!=old.keys()-{'name'}:
                raise ValueError(f'Wrong guard schema in {folder}.')
            compare(r,old,' '.join(r.keys()-{'next_bad'}),2.e-6)
            guards.append(dict(name=name,**r,reference_bad=old['next_bad']))
        sites = {r['expert']:int(r['sites']) for r in log}
        info = {k:ref[k] for k in ('group','name','K','d')}
        records.extend(dict(**info,**r) for r in fits(folder/'fit.csv',sites))
    if original:
        raise ValueError('Unpaired training controls.')
    dest.mkdir(parents=True,exist_ok=True)
    for key,data in [('scores',scores),('fit',records),('guard',guards)]:
        table(dest/f'landing_series_{key}.csv',data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--reference',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest,cfg.reference)
