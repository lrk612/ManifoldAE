"""Check unscreened gate-normal decoder corrections on the fixed analytic meshes."""
import argparse
from itertools import product
from pathlib import Path

from chord_mesh_report import FIELDS,SEEDS
from domain_report import compare
from mesh_direction_report import DOMAIN,EXPERTS,FIXED,check_mesh,read
from report import HERE,rows,table


FITTED = ('residual','normal','twice')
TAGS = ('base',*FITTED)
FIT = set('tag expert n centers constraints second pairs outside lost rescued max_shift'.split())


def strength(path,K,size=None):
    """Read strength.csv or normal.csv. Optional size counts all training observations."""
    batch = read(path,FIT)
    for r in batch:
        for k in FIT-{'tag'}:
            r[k] = float(r[k]) if k=='max_shift' else int(r[k])
    group = {(r['tag'],r['expert']):r for r in batch}
    if len(batch)!=len(group) or set(group)!=set(product(FITTED,range(K))):
        raise ValueError(f'Incomplete or duplicate direction fit in {path}.')
    for (tag,i),r in group.items():
        compare(r,group['normal',i],'n centers constraints pairs outside',0.)
        n,p,old = r['n'],r['pairs'],r['outside']
        # Each shared point can also impose one constraint for the source chart itself.
        if (not 0<r['centers']<=min(n,64) or p>n*(K-1)
                or max(r['constraints'],r['second'])>p+min(n,p)
                or tag!='twice' and r['second'] or r['rescued']>old or r['lost']>p-old):
            raise ValueError(f'Invalid overlap or constraint counts in {path}/{i}/{tag}.')
        if not r['constraints'] and (r['second'] or r['max_shift'] or r['lost'] or r['rescued']):
            raise ValueError(f'Changed a chart without constraints in {path}/{i}/{tag}.')
        if tag=='twice' and not r['second']:
            compare(r,group['normal',i],'lost rescued max_shift',1.e-10)
    stats = [group['normal',i] for i in range(K)]
    pairs = sum(r['pairs'] for r in stats)
    if pairs%2 or any(2*r['pairs']>pairs for r in stats):
        raise ValueError(f'Asymmetric overlap counts in {path}.')
    if size is not None:
        # Membership multiplicity c contributes c-1 extra sites and c(c-1) ordered pairs.
        extra = sum(r['n'] for r in stats)-size
        if max(r['n'] for r in stats)>size or not 2*extra<=pairs<=K*extra:
            raise ValueError(f'Training cover does not match {size} observations in {path}.')
    return batch


def collect(root,dest,reference=HERE/'results'):
    controls = [r for r in rows(reference/'spatial_mesh.csv') if r['tag']=='base']
    refs = {(int(r['seed']),r['name']):r for r in controls}
    if (len(controls)!=len(refs) or set(refs)!=set(product(SEEDS,EXPERTS))
            or any(r['study']!='CA' or r.keys()!=FIELDS|{'study'} for r in controls)):
        raise ValueError('Expected one CA base per mesh and seed.')

    scores,fits = [],[]
    for seed,name in product(SEEDS,EXPERTS):
        folder = root/'studyCJ'/str(seed)/name
        meta = dict(name=name,seed=seed,K=EXPERTS[name],d=1 if name=='circle' else 2)
        records = strength(folder/'strength.csv',EXPERTS[name],5000)
        fits.extend(dict(study='CJ',**meta,**r) for r in records)
        pairs = sum(r['n']*(r['n']-1)//2 for r in records if r['tag']=='normal')
        batch = read(folder/'metrics.csv',FIELDS)
        models = {r['tag']:r for r in batch}
        if len(batch)!=len(TAGS) or set(models)!=set(TAGS):
            raise ValueError(f'Incomplete or duplicate direction comparison in {folder}.')
        ref = refs[seed,name]
        compare(models['base'],ref,' '.join(sorted(FIELDS)),1.e-9)
        for tag in TAGS:
            r = models[tag]
            if (any(r[k]!=str(v) for k,v in meta.items()) or int(r['train_bad'])>pairs
                    or any(r[k]!=ref[k] for k in DOMAIN.split())):
                raise ValueError(f'Invalid mesh, support or training count in {folder}/{tag}.')
            # BC's unscreened checks allow nonzero training failures. Keep the original row.
            check_mesh(dict(r,tag='raw_step'),ref,'BC')
            compare(r,ref,FIXED+' exact_rms',1.e-9)
            scores.append(dict(study='CJ',**r))

    dest.mkdir(parents=True,exist_ok=True)
    table(dest/'gate_direction_mesh.csv',scores)
    table(dest/'gate_direction_mesh_fit.csv',fits)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--reference',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest,cfg.reference)
