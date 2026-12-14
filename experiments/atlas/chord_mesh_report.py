"""Pair chord-based coordinates with the original screened encoder on held-out meshes."""
import argparse
from itertools import product
from pathlib import Path

from domain_report import compare
from mesh_direction_report import DOMAIN,EXPERTS,FIXED,METRICS,check_mesh,read
from report import HERE,rows,table


SEEDS = (1,4,5)
TAGS = ('base','chord','chord_cov')
FIELDS = METRICS|{'exact_rms','lower_rms'}
FIT = set('expert n alpha full_max full_rho selected_max selected_rho spacing fraction centers'.split())
STEPS = {0.}|{2.**-i for i in range(11)}


def controls(reference):
    def index(file,fit=False):
        refs = {}
        for r in rows(reference/file):
            if r['tag']!='raw_safe':
                continue
            key = int(r['seed']),r['name']
            if fit:
                key += (int(r['expert']),)
            if r['study']!='BC' or key in refs:
                raise ValueError(f'Unexpected or duplicate reference in {file}: {key}')
            refs[key] = r
        return refs
    return index('direction_mesh.csv'),index('direction_mesh_fit.csv',True)


def check_fit(r,ref,d):
    n,centers,alpha = int(r['n']),int(r['centers']),float(r['alpha'])
    full = float(r['full_max'])<=.05 and float(r['full_rho'])<1.
    if (n!=int(ref['n']) or not d+1<n<=5000 or float(r['spacing'])<=0
            or not 0<centers<=min(64,n) or float(r['fraction'])>1.
            or alpha not in STEPS or (alpha==1.)!=full
            or float(r['selected_max'])>.05 or float(r['selected_rho'])>=1.):
        raise ValueError(f'Invalid chord fit or failed training admission for expert {r["expert"]}.')
    if full:
        compare(r,dict(selected_max=r['full_max'],selected_rho=r['full_rho']),
                'selected_max selected_rho',1.e-9)


def collect(root,dest,reference=HERE/'results'):
    refs,charts = controls(reference)
    scores,fits = [],[]
    for seed,name in product(SEEDS,EXPERTS):
        K,d = EXPERTS[name],1 if name=='circle' else 2
        meta = dict(name=name,seed=seed,K=K,d=d)
        folder = root/'studyBT'/str(seed)/name
        ref = refs.pop((seed,name),None)
        batch = read(folder/'metrics.csv',FIELDS)
        models = {r['tag']:r for r in batch}
        if not ref or len(models)!=len(batch) or set(models)!=set(TAGS):
            raise ValueError(f'Incomplete or duplicate comparison in {folder}.')
        for tag in TAGS:
            r = models[tag]
            if (any(r[k]!=str(v) for k,v in meta.items())
                    or any(r[k]!=ref[k] for k in DOMAIN.split())):
                raise ValueError(f'Changed system, seed or candidate domain in {folder}/{tag}.')
            check_mesh(r,ref,'BC')
            scores.append(dict(study='BT',**r))
        compare(models['base'],ref,' '.join(FIELDS-{'tag'}),1.e-9)
        # Only the last inverse changes between these two models.
        compare(models['chord'],models['chord_cov'],FIXED+' exact_rms',1.e-9)

        batch = read(folder/'strength.csv',FIT)
        experts = {int(r['expert']):r for r in batch}
        if len(batch)!=K or set(experts)!=set(range(K)):
            raise ValueError(f'Incomplete or duplicate chord fit in {folder}.')
        for i in range(K):
            r = experts[i]
            anchor = charts.pop((seed,name,i),None)
            if not anchor or any(anchor[k]!=str(v) for k,v in meta.items()):
                raise ValueError(f'Missing training support for {folder}/{i}.')
            check_fit(r,anchor,d)
            fits.append(dict(study='BT',**meta,tag='chord_cov',**r))
    if refs or charts:
        raise ValueError('Unexpected reference models or experts.')
    dest.mkdir(parents=True,exist_ok=True)
    table(dest/'chord_mesh.csv',scores)
    table(dest/'chord_mesh_fit.csv',fits)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--reference',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest,cfg.reference)
