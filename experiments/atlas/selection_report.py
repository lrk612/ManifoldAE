"""Reconstruct both training choices independently before inspecting test metrics."""
import argparse
from itertools import product
from pathlib import Path

from chord_mesh_report import FIELDS,SEEDS
from domain_report import compare
from mesh_direction_report import DOMAIN,EXPERTS,check_mesh,read
from report import HERE,rows,table
from step_report import paired


TAGS = ('base','second','field','matched','margin','aligned')
RULES = ('admit','preserve')
COLUMNS = set(('expert tag train_n train_errors train_bad accepted sites ties mse errors tie_errors '
               'ordered outside bad eligible admit preserve').split())


def choices(path,K,*,audit=None):
    records = read(path,COLUMNS)
    group = {(int(r['expert']),r['tag']):r for r in records}
    if len(group)!=len(records) or set(group)!=set(product(range(K),TAGS)):
        raise ValueError(f'Incomplete choices in {path}.')
    for r in records:
        for k in COLUMNS-{'tag'}:
            r[k] = float(r[k]) if k=='mse' else int(r[k])
    replay = {} if audit is None else {(r['expert'],r['tag']):r for r in audit}
    for i in range(K):
        base = group[i,'base']
        if not base['accepted']:
            raise ValueError('Original training chart was not admitted.')
        for t in TAGS:
            r = group[i,t]
            compare(r,base,'train_n sites ties ordered',0.)
            n,s = r['train_n'],r['sites']
            if (not 0<n<=s-r['ties'] or not r['tie_errors']<=min(r['ties'],r['errors'])
                    or r['errors']>s or r['bad']>s*(s-1)//2 or r['train_bad']>n*(n-1)//2
                    or r['train_errors']>n or r['outside']>r['ordered']
                    or r['accepted']!=int(not r['train_errors'] and not r['train_bad'])):
                raise ValueError(f'Invalid training checks for chart {i}.')
            eligible = r['accepted'] and all(r[k]<=base[k] for k in
                       ('errors','tie_errors','bad','outside','mse'))
            if r['eligible']!=int(eligible):
                raise ValueError('Archive condition changed.')
        for key,flag,order in [('admit','accepted',('mse',)),
                               ('preserve','eligible',('tie_errors','outside','mse'))]:
            selected = min((t for t in TAGS if group[i,t][flag]),
                           key=lambda t:tuple(group[i,t][k] for k in order))
            if any(group[i,t][key]!=int(t==selected) for t in TAGS):
                raise ValueError('Choice inconsistent with training data.')
            if audit is not None:
                actual = replay[i,key]
                compare(group[i,selected],actual,'sites ties errors bad',0.)
                compare(base,dict(errors=actual['old_errors'],bad=actual['old_bad']),'errors bad',0.)
    return records


def collect(root,dest,reference=HERE/'results'):
    refs = {(int(r['seed']),r['name']):r for r in rows(reference/'spatial_mesh.csv')
            if r['tag']=='base'}
    logs,scores = [],[]
    for seed,name in product(SEEDS,EXPERTS):
        folder = root/'studyDW'/str(seed)/name
        info = dict(name=name,seed=seed,K=EXPERTS[name],d=1 if name=='circle' else 2)
        ref = refs[seed,name]
        log = choices(folder/'strength.csv',EXPERTS[name])
        if any(r['ties'] or r['sites']!=r['train_n'] or r['errors']!=r['train_errors']
               or r['bad']!=r['train_bad'] for r in log):
            raise ValueError('Mesh selection should only see the training cloud.')
        logs.extend(dict(study='DW',**info,**r) for r in log)
        batch = read(folder/'metrics.csv',FIELDS)
        paired(batch,('base',*RULES),DOMAIN.split())
        for r in batch:
            if any(r[k]!=str(v) for k,v in info.items()):
                raise ValueError('Invalid shape or seed.')
            check_mesh(dict(r,tag='raw_safe'),ref,'BC')
            if r['tag']=='base':
                compare(r,ref,' '.join(sorted(FIELDS)),1.e-9)
            scores.append(dict(study='DW',**r))
    dest.mkdir(parents=True,exist_ok=True)
    table(dest/'selection_mesh.csv',scores)
    table(dest/'selection_mesh_fit.csv',logs)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--reference',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest,cfg.reference)
