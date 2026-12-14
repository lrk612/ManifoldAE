"""Isolate the SLSQP iteration limit from the data, initial model and objective."""
import argparse
from itertools import product
from pathlib import Path

from domain_report import compare
from report import HERE,rows,table
from spatial_mesh_report import gather
from spatial_training_report import CASES,EXPERTS,SEEDS,strength


def collect(root,dest,reference=HERE/'results'):
    data = dict(mesh=gather(root,reference,'CM'),mesh_strength=[],strength=[])
    for seed,name in product(SEEDS,EXPERTS):
        K = EXPERTS[name]
        info = dict(study='CM',name=name,seed=seed,K=K,d=1 if name=='circle' else 2)
        fit = strength(root/'studyCM'/str(seed)/name,K,name)
        data['mesh_strength'].extend(dict(**info,**r) for r in fit.values())
    for case,K in CASES.items():
        name = 'ks' if case.startswith('ks') else 'lorenz'
        info = dict(study='CN',case=case,name=name,K=K,d=2)
        fit = strength(root/'studyCN'/case,K,name)
        data['strength'].extend(dict(**info,**r) for r in fit.values())
    for key,batch in data.items():
        def index(q):
            return tuple(str(q.get(k,'')) for k in ('name','case','seed','tag','expert'))
        old = {index(q):q for q in rows(reference/f'spatial_{key}.csv')}
        for r in batch:
            ref = old.pop(index(r))
            if r.keys()!=ref.keys():
                raise ValueError('Different iteration comparison fields.')
            fixed = r.keys()-{'study'}
            if r['tag'] in ('local','protected'):
                fixed = ('n centers ties caps ordered outside threats point_caps before safe'.split()
                         if 'expert' in r else 'n support overlap ordered_pairs ordered_triples'.split())
            compare({k:str(v) for k,v in r.items()},ref,' '.join(fixed),1.e-9)
        if old:
            raise ValueError('Missing iteration comparison.')
    dest.mkdir(parents=True,exist_ok=True)
    for key,batch in data.items():
        table(dest/f'spatial_long_{key}.csv',batch)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--reference',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest,cfg.reference)
