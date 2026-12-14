"""Validate smooth coordinate corrections against the identical archived charts."""
import argparse
from itertools import product
from pathlib import Path

from chord_mesh_report import FIELDS,SEEDS
from domain_report import compare
import latent_report as direct
from mesh_direction_report import EXPERTS,check_mesh,read
from regression_report import CASES
from report import HERE,rows,table
from step_report import paired


TAGS = ('base','fit','carry','guard','retain')
JOBS = ('GC','GE','GD')
JOINED = ('base','second','half','sum','limited')
CHALLENGE = ('GJ',('20270516','20270523'))


def verify(r):
    n = int(r['n'])
    if not 0<=int(r['new_errors'])<=int(r['errors'])<=n:
        raise ValueError('Invalid error count.')
    if int(r['near'])>min(150000,n*(n-1)//2):
        raise ValueError('Invalid secant shortlist.')
    if r['tag']=='retain':
        if (float(r['step']) not in {0.,*(2.**(-i) for i in range(13))}
                or int(r['lost']) or int(r['new_errors']) or float(r['mse'])>1.+1.e-10):
            raise ValueError('Failed to preserve a training point or domain.')
    elif float(r['step'])!=1.:
        raise ValueError('Unexpected step in an unfiltered model.')


def fit(root,reference):
    old = {(r['case'],r['expert']):r for r in rows(reference/'landing_audit.csv')
           if r['tag']=='safe'}
    result = []
    for case,K in CASES.items():
        folder = root/'studyGB'/case
        params = dict(expert=tuple(map(str,range(K))),tag=TAGS[1:])
        data = direct.read(folder/'fit.csv',**params)
        audit = direct.read(folder/'audit.csv',**params)
        for (i,tag),r in data.items():
            verify(r)
            check = audit[i,tag]
            compare(r,data[i,'fit'],'n ties near',0.)
            compare(check,old[case,i],'sites ties pairs old_bad old_errors',0.)
            if (r['n'],r['ties'],r['errors'],r['new_errors'])!=(
                    check['sites'],check['ties'],check['errors'],check['added_errors']):
                raise ValueError('Inconsistent replay of training sites.')
            for k,total in [('bad','pairs'),('errors','sites')]:
                a,b,c = [int(check[p+k]) for p in ('old_','','added_')]
                if not max(0,b-a)<=c<=min(b,int(check[total])-a):
                    raise ValueError('Invalid training repair count.')
                if tag=='retain' and c:
                    raise ValueError('Retained encoder changed a passing test.')
            result.append(dict(case=case,study='GB',**r,**{k:v for k,v in check.items()
                              if k not in r and k not in ('sites','added_errors')}))
    return result


def mesh(root,reference):
    controls = {(r['name'],int(r['seed'])):r for r in rows(reference/'landing_mesh.csv')
                if r['tag']=='base'}
    original = {(r['name'],int(r['seed']),r['expert']):r for r in rows(reference/'landing_mesh_fit.csv')
                if r['tag']=='field'}
    records,checks = [],[]
    for name,seed in product(EXPERTS,SEEDS):
        path = root/'studyGF'/str(seed)/name
        group = read(path/'metrics.csv',FIELDS)
        paired(group,direct.TAGS+TAGS[1:],['name','seed','K','d'])
        base = controls[name,seed]
        for r in group:
            if (r['name'],int(r['seed']))!=(name,seed):
                raise ValueError('Swapped mesh or seed.')
            check_mesh(r,base,'BC')
            if r['tag']=='base':
                compare(r,base,' '.join(FIELDS),1.e-8)
            records.append(dict(study='GF',**r))
        log = direct.read(path/'strength.csv',tag=TAGS[1:],expert=tuple(map(str,range(EXPERTS[name]))))
        for (tag,k),r in log.items():
            verify(r)
            compare(r,original[name,seed,k],'n',0.)
            compare(r,log['fit',k],'near',0.)
            checks.append(dict(name=name,seed=seed,**r))
    return records,checks


def joined(root,reference):
    data = direct.read_study(root,('GG','GH','GI'),JOINED,reference,challenge=CHALLENGE)
    original = direct.read_study(root,direct.JOBS,direct.TAGS,reference)
    for key,batch in data.items():
        axes = tuple(k for k in ('case','tag','split','expert','seed','part') if k in batch[0])
        def index(r):
            return tuple(r[k] for k in axes)
        ref = {index(r):r for r in original[key] if r['tag'] in JOINED}
        for r in batch:
            if r['tag'] in direct.TAGS and r['study']!='GJ':
                compare(r,ref.pop(index(r)),' '.join(r.keys()-{'study'}),2.e-7)
        if ref:
            raise ValueError('Missing base or second projection.')
    return data


def collect(root,dest,reference=HERE/'results'):
    data = direct.read_study(root,JOBS,TAGS,reference)
    data['fit'] = fit(root,reference)
    data['mesh'],data['mesh_fit'] = mesh(root,reference)
    dest.mkdir(parents=True,exist_ok=True)
    for key,items in data.items():
        table(dest/f'code_transport_{key}.csv',items)
    for key,items in joined(root,reference).items():
        table(dest/f'joined_{key}.csv',items)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
