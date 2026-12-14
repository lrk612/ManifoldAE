"""Pair spatial decoder corrections on fixed coordinates and fresh trajectories."""
import argparse
from pathlib import Path

from domain_report import compare
from report import HERE,rows,table
from scale_report import SPLITS,gather


CONTROLS = ('base','noise_cov','screen')
TAGS = (*CONTROLS,'constant','local','protected')
STUDIES = {'BX':SPLITS['BL'],
           'BY':dict(ks=SPLITS['BM']['ks'],lorenz={s:(20000,19990,None) for s in ('20270218','20270225')})}


def controls(data,reference):
    # Only BX repeats all the original evaluation tracks. BZ uses new initial noise.
    for name,extra in [('scores',()),('charts',('expert',)),('boundary',('policy',))]:
        def key(r):
            return tuple(r[k] for k in ('case','split','tag',*extra))
        old = [r for r in rows(reference/f'scale_{name}.csv')
               if r['study']=='BL' and r['tag'] in CONTROLS]
        refs = {key(r):r for r in old}
        if len(refs)!=len(old):
            raise ValueError(f'Duplicate scale {name} control.')
        for r in data[name]:
            if r['study']!='BX' or r['tag'] not in CONTROLS:
                continue
            ref = refs.pop(key(r),None)
            if not ref or r.keys()!=ref.keys():
                raise ValueError(f'Missing or changed scale {name} control {key(r)}.')
            compare(r,ref,' '.join(sorted(r.keys()-{'study'})),1.e-9)
        if refs:
            raise ValueError(f'Incomplete BX {name} comparisons.')


def collect(root,dest,reference=HERE/'results'):
    data = gather(root,TAGS,studies=STUDIES,sampling=('BZ',range(9301,9305)))
    controls(data,reference)
    dest.mkdir(parents=True,exist_ok=True)
    for key,batch in data.items():
        table(dest/f'spatial_{key}.csv',batch)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--reference',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest,cfg.reference)
