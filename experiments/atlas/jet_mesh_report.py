"""Pair point-cloud chart updates with the screened encoder on held-out meshes."""
import argparse
from itertools import product
from pathlib import Path

from chord_mesh_report import FIELDS,SEEDS,controls
from domain_report import compare
from mesh_direction_report import DOMAIN,EXPERTS,check_mesh,read
from report import HERE,table


CLOUD = ('cloud_value','cloud_plane','cloud_joint')
TAGS = ('base',*CLOUD)
FIT = set('tag expert d points valid share rms updated change'.split())


def check_fit(r,anchor,first):
    n,d,valid = (int(r[k]) for k in ('points','d','valid'))
    share,old,new,change = (float(r[k]) for k in ('share','rms','updated','change'))
    # Invalid neighborhoods contribute zero to the mean explained energy.
    if (n!=int(anchor['n']) or d!=int(anchor['d']) or not d<n<=5000
            or not 0<=valid<=n or share>valid/n+1.e-12 or bool(valid)!=bool(share)
            or not abs(old-new)-1.e-12<=change<=old+new+1.e-12):
        raise ValueError(f'Invalid point-cloud fit for {r["tag"]}, expert {r["expert"]}.')
    compare(r,first,'d points valid share rms',1.e-12)


def collect(root,dest,reference=HERE/'results'):
    refs,charts = controls(reference)
    scores,fits = [],[]
    for seed,name in product(SEEDS,EXPERTS):
        folder = root/'studyKY'/str(seed)/name
        K = EXPERTS[name]
        meta = dict(name=name,seed=seed,K=K,d=1 if name=='circle' else 2)
        batch = read(folder/'strength.csv',FIT)
        updates = {(r['tag'],int(r['expert'])):r for r in batch}
        if len(batch)!=len(updates) or set(updates)!=set(product(CLOUD,range(K))):
            raise ValueError(f'Incomplete or duplicate point-cloud fit in {folder}.')
        pairs = 0
        for i in range(K):
            anchor = charts.pop((seed,name,i),None)
            if not anchor or any(anchor[k]!=str(v) for k,v in meta.items()):
                raise ValueError(f'Missing training support for {folder}/{i}.')
            n = int(anchor['n'])
            pairs += n*(n-1)//2
            for tag in CLOUD:
                r = updates[tag,i]
                check_fit(r,anchor,updates[CLOUD[0],i])
                fits.append(dict(study='KY',name=name,seed=seed,K=K,**r))

        ref = refs.pop((seed,name),None)
        batch = read(folder/'metrics.csv',FIELDS)
        models = {r['tag']:r for r in batch}
        if not ref or len(models)!=len(batch) or set(models)!=set(TAGS):
            raise ValueError(f'Incomplete or duplicate mesh comparison in {folder}.')
        for tag in TAGS:
            r = models[tag]
            if (any(r[k]!=str(v) for k,v in meta.items())
                    or any(r[k]!=ref[k] for k in DOMAIN.split()) or int(r['train_bad'])>pairs):
                raise ValueError(f'Changed system, seed, domain or invalid counts in {folder}/{tag}.')
            # Only the baseline was screened. Apply the existing unscreened checks
            # to all three fits and retain their actual train_bad counts and tags.
            check_mesh(r if tag=='base' else dict(r,tag='raw_step'),ref,'BC')
            scores.append(dict(study='KY',**r))
        compare(models['base'],ref,' '.join(FIELDS-{'tag'}),1.e-9)
    if refs or charts:
        raise ValueError('Unexpected reference models or experts.')
    dest.mkdir(parents=True,exist_ok=True)
    table(dest/'jet_mesh.csv',scores)
    table(dest/'jet_mesh_fit.csv',fits)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--reference',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest,cfg.reference)
