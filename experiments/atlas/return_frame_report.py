"""Pair bounded coordinate returns with the unmodified base and local decoders."""
import argparse
from itertools import product
import math
from pathlib import Path

from chord_mesh_report import FIELDS,SEEDS
from domain_report import compare
from mesh_direction_report import DOMAIN,EXPERTS,FIXED,check_mesh,read
from report import HERE,rows,table


PARENTS = ('base','local')
TAGS = tuple(p+s for p in PARENTS for s in ('','_1','_2'))
FIT = set('tag expert n radius return_max derivative_max noncontracting'.split())


def training(folder,K,*,size=5000,file='strength.csv'):
    batch = read(folder/file,FIT)
    records = {(r['tag'],int(r['expert'])):r for r in batch}
    if len(batch)!=len(records) or set(records)!=set(product(TAGS,range(K))):
        raise ValueError(f'Incomplete or duplicate return fit in {folder}.')
    for (tag,i),r in records.items():
        parent = records[tag.split('_')[0],i]
        n,bad = int(r['n']),int(r['noncontracting'])
        if (not 0<n<=size or n!=int(records['base',i]['n']) or not 0<=bad<=n
                or bool(bad)!=(float(r['derivative_max'])>=1.)):
            raise ValueError(f'Invalid return support or derivative counts in {folder}/{tag}/{i}.')
        # The cap is set before applying either iteration, in single precision.
        expected = max(1.e-6,2*float(parent['return_max']))
        radius = float(r['radius'])
        if (radius<1.e-6 or radius!=float(parent['radius'])
                or not math.isclose(radius,expected,rel_tol=2.e-5,abs_tol=2.e-6)):
            raise ValueError(f'Invalid shared return radius in {folder}/{tag}/{i}.')
    sizes = [int(records['base',i]['n']) for i in range(K)]
    if sum(sizes)<size:
        raise ValueError(f'Incomplete training cover in {folder}.')
    return batch,sum(n*(n-1)//2 for n in sizes)


def collect(root,dest,reference=HERE/'results'):
    controls = [r for r in rows(reference/'spatial_mesh.csv') if r['tag'] in PARENTS]
    refs = {(int(r['seed']),r['name'],r['tag']):r for r in controls}
    if (len(controls)!=len(refs) or set(refs)!=set(product(SEEDS,EXPERTS,PARENTS))
            or any(r['study']!='CA' or r.keys()!=FIELDS|{'study'} for r in controls)):
        raise ValueError('Expected one CA base and local control for each mesh and seed.')

    scores,fits = [],[]
    for seed,name in product(SEEDS,EXPERTS):
        folder = root/'studyCE'/str(seed)/name
        meta = dict(name=name,seed=seed,K=EXPERTS[name],d=1 if name=='circle' else 2)
        records,pairs = training(folder,EXPERTS[name])
        fits.extend(dict(study='CE',**meta,**r) for r in records)
        batch = read(folder/'metrics.csv',FIELDS)
        models = {r['tag']:r for r in batch}
        if len(batch)!=len(TAGS) or set(models)!=set(TAGS):
            raise ValueError(f'Incomplete or duplicate return comparison in {folder}.')
        base = refs[seed,name,'base']
        for tag in TAGS:
            r = models[tag]
            if (any(r[k]!=str(v) for k,v in meta.items()) or int(r['train_bad'])>pairs
                    or any(r[k]!=base[k] for k in DOMAIN.split())):
                raise ValueError(f'Invalid mesh, candidate domain or training count in {folder}/{tag}.')
            # Reuse BC's unscreened checks. Preserve the true tag and all failures in the output.
            check_mesh(dict(r,tag='raw_step'),base,'BC')
            compare(r,base,FIXED+' exact_rms',1.e-9)
            if tag in PARENTS:
                compare(r,refs[seed,name,tag],' '.join(sorted(FIELDS)),1.e-9)
            scores.append(dict(study='CE',**r))

    dest.mkdir(parents=True,exist_ok=True)
    table(dest/'return_frame.csv',scores)
    table(dest/'return_frame_fit.csv',fits)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--reference',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest,cfg.reference)
