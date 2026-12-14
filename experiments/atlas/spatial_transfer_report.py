"""Audit the paired field and time-series scores and training-only spatial fits."""
import argparse
import math
from pathlib import Path

from domain_report import compare
from observed_transfer_report import FIELDS,FIXED,NAMES,guard,score
from report import HERE,rows,table
from spatial_training_report import FITTED,FIELDS as SCHEMA,REAL
from step_report import paired


TAGS = ('relative','ridge',*FITTED)
BASIC = {'expert','n','centers','tag'}
COLUMNS = [k for k in SCHEMA['strength'].split() if k!='ties']


def fits(folder,log):
    sites = {int(r['expert']):int(r['sites']) for r in log}
    data = {}
    for r in rows(folder/'fit.csv'):
        if r.keys() not in (BASIC,set(COLUMNS)) or None in r.values():
            raise ValueError(f'Invalid fit schema in {folder}.')
        # Even a nonempty chart may have too few distinct codes for a basis.
        empty = int(r['centers'])==0
        for k in COLUMNS:
            if empty and k not in BASIC:
                if r.get(k):
                    raise ValueError(f'Unexpected {k} without a basis in {folder}.')
                r[k] = ''
            elif k!='tag':
                v = r.get(k,'')
                r[k] = float(v) if k in REAL else int(v)
                if not 0<=r[k]<math.inf:
                    raise ValueError(f'Invalid {k} in {folder}.')
        key = r['expert'],r['tag']
        if key in data or sites.get(key[0])!=r['n'] or r['centers']>min(r['n'],64):
            raise ValueError(f'Duplicate fit or changed support in {folder}/{key}.')
        data[key] = {k:r[k] for k in COLUMNS}
    if set(data)!={(i,t) for i in sites for t in FITTED}:
        raise ValueError(f'Incomplete fit in {folder}.')
    for (i,tag),r in data.items():
        ref = data[i,'constant']
        compare(r,ref,'n centers caps ordered outside threats point_caps before',0.)
        if not r['centers']:
            continue
        n = r['n']
        protected = tag=='protected'
        kept = r['ordered']-r['outside']
        count = r['threats']+r['point_caps']+(r['caps'] if protected else 0)
        if (r['point_caps']>n or r['threats']>n*(n-1)//2 or r['active']>min(count,384)
                or r['ordered']>n*(len(sites)-1) or r['caps']>min(n,kept)
                or not r['lost']<=r['reserve_fail']<=kept or protected and r['reserve_fail']):
            raise ValueError(f'Invalid constraints in {folder}/{i}/{tag}.')
        # Feasible backtracking or a constant fallback can survive failed SLSQP.
        limit = ref['after'] if tag=='local' else r['before']
        if (r['converged'] not in (0,1) or r['shrink']>1 or not r['safe']<=ref['safe']<=1
                or r['minimum']>r['mean']+1.e-12 or r['mean']>r['maximum']+1.e-12
                or r['maximum']>1+1.e-12 or r['after']>limit+1.e-10*max(1.,limit)
                or tag=='local' and r['safe']!=ref['safe']):
            raise ValueError(f'Invalid calibration in {folder}/{i}/{tag}.')
        if tag=='constant' and (r['active'] or r['shrink']!=1.
                                or max(abs(r[k]-r['safe']) for k in ('minimum','mean','maximum'))>1.e-12):
            raise ValueError(f'Invalid constant scale in {folder}/{i}.')
    return data.values()


def lo_precision(folder,baseline):
    repeated,edges = rows(folder/'repeat.csv'),rows(folder/'edges.csv')
    if len(repeated)!=6 or len(edges)!=4 or {(r['bits'],r['expert']) for r in edges}!={
            (p,i) for p in ('32','64') for i in ('0','1')}:
        raise ValueError('Incomplete independent LO check.')
    old = {r['expert']:r for r in baseline}
    for turn in range(3):
        batch = [r for r in repeated if int(r['turn'])==turn]
        guard(batch,2,4096)
        for r in batch:
            compare(r,old[r['expert']],'sites edges alpha',0.)
    for r in edges:
        if (not 0<=int(r['bad'])<=int(r['edges']) or not 0<=float(r['closest'])<math.inf
                or not 0<=int(r['near'])<=int(r['edges']) or not 0<=int(r['a'])<int(r['b'])<4096):
            raise ValueError('Invalid native field check.')
        compare(r,old[r['expert']],'edges',0.)
        for q in repeated:
            if q['expert']==r['expert']:
                r['guard_'+q['turn']] = q['next_bad']
    return edges


def collect(root,dest,reference=HERE/'results'):
    controls = [r for r in rows(reference/'observed_transfer.csv') if r['tag']=='relative']
    old = {r['name']:r for r in controls}
    original = rows(reference/'observed_guard.csv')
    training = {(r['name'],r['expert']):r for r in original}
    if set(old)!=set(NAMES) or len(old)!=len(controls) or len(training)!=len(original):
        raise ValueError('Missing or duplicate transfer controls.')
    scores,records,decisions = [],[],[]
    for name in NAMES:
        folder = root/'studyCD'/name
        batch,log = rows(folder/'scores.csv'),rows(folder/'guard.csv')
        ref = old[name]
        keys = ref.keys()-({'group'} if name in FIELDS else {'soft_nrmse','hard_nrmse'})
        paired(batch,TAGS,FIXED)
        for r in batch:
            if r.keys()!=keys or r['name']!=name or r.get('group','field')!=ref['group']:
                raise ValueError(f'Wrong system, group or score schema for {name}.')
            score(r)
            if r['tag']=='relative':
                compare(r,ref,' '.join(keys),2.e-6)
        guard(log,int(ref['K']),4096 if name in FIELDS else 8192)
        for r in log:
            control = training.pop((name,r['expert']),None)
            if not control or r.keys()!=control.keys()-{'name'}:
                raise ValueError(f'Missing or invalid guard for {name}.')
            # Verify the chosen model and preserve both finite-precision counts.
            compare(r,control,' '.join(r.keys()-{'next_bad'}),2.e-6)
            decisions.append(dict(name=name,**r,reference_bad=control['next_bad']))
        info = {k:ref[k] for k in ('group','name','K','d')}
        scores.extend({'group':ref['group'],**r} for r in batch)
        records.extend(dict(**info,**r) for r in fits(folder,log))
    if training or len(scores)!=70 or len(records)!=444:
        raise ValueError('Incomplete spatial transfer audit.')
    dest.mkdir(parents=True,exist_ok=True)
    table(dest/'spatial_transfer.csv',scores)
    table(dest/'spatial_transfer_fit.csv',records)
    table(dest/'spatial_guard.csv',decisions)
    table(dest/'spatial_lo_precision.csv',lo_precision(root/'studyCO/lo',
          [r for r in decisions if r['name']=='lo']))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--reference',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest,cfg.reference)
