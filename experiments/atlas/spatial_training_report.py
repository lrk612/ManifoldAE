"""Check the spatial fit, independent training replay and held-out overlap counts."""
import argparse
from itertools import product
import math
from pathlib import Path

from chord_mesh_report import SEEDS
from domain_report import compare
from mesh_direction_report import EXPERTS
from regression_report import CASES
from report import HERE,rows,table
from spatial_report import STUDIES,TAGS


FITTED = ('constant','local','protected')
FIELDS = dict(strength='tag expert n centers ties caps ordered outside lost reserve_fail threats point_caps '
                       'active converged safe shrink minimum mean maximum before after',
              audit='expert tag sites ties old_errors errors added_errors pairs old_bad bad added_bad',
              overlap='split tag lost rescued missed_grid ordered_pairs outside singular transition_min '
                      'transition_max roundtrip_max roundtrip_p95 ordered_triples triple_c1_max triple_c1_p95')
REAL = set('safe shrink minimum mean maximum before after transition_min transition_max '
           'roundtrip_max roundtrip_p95 triple_c1_max triple_c1_p95'.split())


def read(folder,key,*,omit=(),**axes):
    data = {}
    for r in rows(folder/(key+'.csv')):
        if r.keys()!=set(FIELDS[key].split())-set(omit) or None in r.values():
            raise ValueError(f'Invalid {key} schema in {folder}.')
        for k,v in r.items():
            if k in ('tag','split'):
                continue
            if k.startswith('triple_c1_') and not int(r['ordered_triples']) and not v:
                continue
            value = float(v) if k in REAL else int(v)
            if not 0<=value<math.inf:
                raise ValueError(f'Invalid {k} in {folder}.')
            r[k] = value
        idx = tuple(r[k] for k in axes)
        if idx in data:
            raise ValueError(f'Duplicate {key} row {idx} in {folder}.')
        data[idx] = r
    if set(data)!=set(product(*axes.values())):
        raise ValueError(f'Missing or unexpected {key} comparisons in {folder}.')
    return data


def strength(folder,K,name):
    group = read(folder,'strength',expert=range(K),tag=FITTED)
    # Full observation archive and number of temporal edges. Mesh fits do not use time.
    size,edges = {'ks':(3939+1303*21,3938+1303*20),'lorenz':(32000,31984)}.get(name,(5000,0))
    ties = sum(group[i,'constant']['ties'] for i in range(K))
    if ties%2 or ties>2*edges:
        raise ValueError(f'Invalid paired tie count in {folder}.')
    for (i,tag),r in group.items():
        ref = group[i,'constant']
        compare(r,ref,'n centers ties caps ordered outside threats point_caps before',0.)
        n = r['n']+r['ties']
        protected = tag=='protected'
        count = r['threats']+r['point_caps']+(r['caps'] if protected else 0)
        if (not 0<r['n']<=size or not 0<r['centers']<=64 or 2*r['ties']>ties
                or r['point_caps']>n or r['threats']>n*(n-1)//2 or r['active']>min(count,384)
                or r['ordered']>n*(K-1) or r['caps']>min(n,r['ordered']-r['outside'])
                or not r['lost']<=r['reserve_fail']<=r['ordered']-r['outside']
                or protected and r['reserve_fail']):
            raise ValueError(f'Invalid spatial support or reserve in {folder}/{i}/{tag}.')
        # SLSQP success and feasibility of the accepted point are separate checks.
        limit = ref['after'] if tag=='local' else r['before']
        if (r['converged'] not in (0,1) or r['shrink']>1 or r['safe']>ref['safe'] or r['safe']>1
                or r['minimum']>r['mean']+1.e-12 or r['mean']>r['maximum']+1.e-12
                or r['maximum']>1+1.e-12 or r['after']>limit+1.e-10*max(1.,limit)):
            raise ValueError(f'Invalid spatial solution in {folder}/{i}/{tag}.')
        if tag=='constant' and (r['active'] or not r['converged'] or r['shrink']!=1.
                                or max(abs(r[k]-r['safe']) for k in ('minimum','mean','maximum'))>1.e-12):
            raise ValueError(f'Incorrect constant scale in {folder}/{i}.')
        if tag=='local' and r['safe']!=ref['safe']:
            raise ValueError(f'Changed constant baseline in {folder}/{i}.')
    return group


def audit(folder,K,fit):
    replay = read(folder,'audit',expert=range(K),tag=TAGS[1:])
    for (i,tag),r in replay.items():
        ref = fit[i,'constant']
        compare(r,replay[i,'noise_cov'],'sites ties old_errors pairs old_bad',0.)
        n = r['sites']
        if (n!=ref['n']+ref['ties'] or r['ties']!=ref['ties'] or r['pairs']!=n*(n-1)//2
                or r['old_bad']+ref['threats']>r['pairs'] or r['old_errors']+ref['point_caps']>n):
            raise ValueError(f'Changed training pool in {folder}/{i}.')
        for key,total in [('errors',n),('bad',r['pairs'])]:
            old,new,added = r['old_'+key],r[key],r['added_'+key]
            if not max(0,new-old)<=added<=min(new,total-old):
                raise ValueError(f'Inconsistent {key} replay in {folder}/{i}/{tag}.')
            if tag in FITTED and added:
                raise ValueError(f'{folder}/{i}/{tag} added {added} training {key}.')
    return replay.values()


def overlap(folder,K,name,*,tags=TAGS,scan=True):
    splits = dict(STUDIES['BY'][name])
    if name=='ks':
        splits = {**STUDIES['BX']['ks'],**splits}
    group = read(folder,'overlap',split=splits,tag=tags,omit=() if scan else ('missed_grid',))
    for (split,tag),r in group.items():
        base = group[split,'base']
        compare(r,base,'ordered_pairs ordered_triples'+(' missed_grid' if scan else ''),0.)
        n,t = r['ordered_pairs'],r['ordered_triples']
        old = base['outside']
        if (not 0<n<=splits[split][0]*K*(K-1) or n%2 or t%6 or t>n*(K-2)
                or r['lost']>n-old or r['rescued']>old or tag=='base' and (r['lost'] or r['rescued'])
                or r['outside']!=old+r['lost']-r['rescued']
                or scan and r['missed_grid']>old-group[split,'noise_cov']['rescued']):
            raise ValueError(f'Invalid directed overlap in {folder}/{split}/{tag}.')
        if (r['singular']>n or bool(r['singular'])!=(r['transition_min']<=1.e-8)
                or r['transition_min']>r['transition_max'] or r['roundtrip_p95']>r['roundtrip_max']
                or (not t and (r['triple_c1_max']!='' or r['triple_c1_p95']!=''))
                or t and r['triple_c1_p95']>r['triple_c1_max']):
            raise ValueError(f'Invalid overlap derivatives in {folder}/{split}/{tag}.')
    return group.values()


def collect(root,dest):
    data = dict(strength=[],mesh_strength=[],audit=[],overlap=[])
    for case,K in CASES.items():
        name = 'ks' if case.startswith('ks') else 'lorenz'
        info = dict(case=case,name=name,K=K,d=2)
        fit = strength(root/'studyBW'/case,K,name)
        data['strength'].extend(dict(study='BW',**info,**r) for r in fit.values())
        data['audit'].extend(dict(study='CB',**info,**r) for r in audit(root/'studyCB'/case,K,fit))
        data['overlap'].extend(dict(study='CC',**info,**r) for r in overlap(root/'studyCC'/case,K,name))
    for seed,name in product(SEEDS,EXPERTS):
        K = EXPERTS[name]
        info = dict(study='CA',name=name,seed=seed,K=K,d=1 if name=='circle' else 2)
        fit = strength(root/'studyCA'/str(seed)/name,K,name)
        data['mesh_strength'].extend(dict(**info,**r) for r in fit.values())
    dest.mkdir(parents=True,exist_ok=True)
    for key,batch in data.items():
        table(dest/f'spatial_{key}.csv',batch)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
