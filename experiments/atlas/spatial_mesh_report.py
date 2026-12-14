"""Check spatial decoder corrections on the same held-out meshes and fixed chart codes."""
import argparse
from itertools import product
from pathlib import Path

from chord_mesh_report import FIELDS,SEEDS
from domain_report import compare
from mesh_direction_report import DOMAIN,EXPERTS,FIXED,check_mesh,read
from report import HERE,rows,table


TAGS = ('base','noise_cov','constant','local','protected')


def gather(root,reference,study):
    # BT's base is raw_safe. The noise_cov decoder is fitted on those coordinates here.
    base = [r for r in rows(reference/'chord_mesh.csv') if r['tag']=='base']
    refs = {(int(r['seed']),r['name']):r for r in base}
    if (len(base)!=len(refs) or set(refs)!=set(product(SEEDS,EXPERTS))
            or any(r['study']!='BT' or r.keys()!=FIELDS|{'study'} for r in base)):
        raise ValueError('Expected exactly one BT base per mesh and seed.')

    scores = []
    for seed,name in product(SEEDS,EXPERTS):
        ref = refs[seed,name]
        path = root/('study'+study)/str(seed)/name/'metrics.csv'
        batch = read(path,FIELDS)
        models = {r['tag']:r for r in batch}
        if len(batch)!=len(TAGS) or set(models)!=set(TAGS):
            raise ValueError(f'Incomplete or duplicate spatial comparison in {path}.')
        for tag in TAGS:
            r = models[tag]
            if (r['name']!=name or int(r['seed'])!=seed or int(r['K'])!=EXPERTS[name]
                    or int(r['d'])!=(1 if name=='circle' else 2)
                    or any(r[k]!=ref[k] for k in DOMAIN.split())):
                raise ValueError(f'Changed mesh, seed or candidate domain in {path} for {tag}.')
            # Use the normal-response bound checks from BC. Only the exact inverse
            # response depends solely on the fixed encoder, not the fitted decoder.
            check_mesh(r,ref,'BC')
            compare(r,ref,FIXED+' exact_rms',1.e-9)
            scores.append(dict(study=study,**r))
        compare(models['base'],ref,' '.join(sorted(FIELDS)),1.e-9)

    return scores


def collect(root,dest,reference=HERE/'results'):
    scores = gather(root,reference,'CA')
    dest.mkdir(parents=True,exist_ok=True)
    table(dest/'spatial_mesh.csv',scores)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--reference',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest,cfg.reference)
