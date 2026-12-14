"""Validate the directed endpoint and visible-tie derivative decomposition."""
import argparse
import math
from pathlib import Path

from domain_report import compare
from regression_report import CASES
from report import HERE,rows,table


METRICS = {v+'_'+p for v in ('full','plane','tangent') for p in ('rms','peak','p95')}
PARTS = ('end','inside','beyond','tie')


def check(r):
    n = int(r['n'])
    if n<0 or n%2 or not 0<=int(r['outside'])<=n:
        raise ValueError('Invalid directed count.')
    if not n:
        if any(r[k] for k in METRICS):
            raise ValueError('Nonempty statistics in an empty cohort.')
        return
    for k in METRICS:
        val = float(r[k])
        if (not 0<=val<math.inf or val>float(r['full_peak'])+1.e-10
                or k.startswith('plane_') and val>1.+1.e-10):
            raise ValueError('Invalid tangent mismatch or derivative maximum.')
    for part in ('peak','rms'):
        a,b,c = (float(r[k+'_'+part])**2 for k in ('full','plane','tangent'))
        if not math.isclose(a,b+c,abs_tol=1.e-10,rel_tol=1.e-10):
            raise ValueError('The two orthogonal contributions do not match the total.')


def collect(root,dest,reference=HERE/'results'):
    precision,events = {},{}
    for study in ('selection','projected'):
        for key,store in [('precision',precision),('boundary',events)]:
            for r in rows(reference/f'{study}_{key}.csv'):
                if key=='boundary' and r['policy']!='hermite':
                    continue
                idx = r['case'],r['split'],r['tag']
                if idx in store:
                    if r['tag']!='base':
                        raise ValueError('Duplicate experiment.')
                    if key=='boundary':
                        compare(r,store[idx],'switches valid inside',0.)
                    else:
                        compare(r,store[idx],'transition_c1_max',1.e-8)
                store[idx] = r
    if precision.keys()!=events.keys():
        raise ValueError('Different endpoint and tie tests.')
    all_rows = []
    for case in CASES:
        raw = rows(root/'studyDX'/case/'planes.csv')
        values = {(r['split'],r['tag'],r['part']):r for r in raw}
        required = {(split,tag,key) for c,split,tag in precision if c==case for key in PARTS}
        if set(values)!=required or len(raw)!=len(required):
            raise ValueError('Incomplete directed seam tests.')
        for r in raw:
            if r.keys()!=METRICS|{'split','tag','part','n','outside'} or None in r.values():
                raise ValueError('Missing seam metric.')
            check(r)
            if r['part']!='end':
                continue
            key = case,r['split'],r['tag']
            s = events[key]
            inside,beyond,tie = (values[key[1],key[2],p] for p in PARTS[1:])
            compare(r,dict(full_peak=precision[key]['transition_c1_max']),'full_peak',1.e-8)
            if (int(r['n'])!=4*int(s['switches']) or int(tie['n'])!=2*int(s['valid'])
                    or not 4*int(s['inside'])<=int(inside['n'])<=2*(int(s['switches'])+int(s['inside']))
                    or any(int(r[k])!=int(inside[k])+int(beyond[k]) for k in ('n','outside'))):
                raise ValueError('Unpaired support sets or switches.')
            for k in ('full_rms','plane_rms','tangent_rms'):
                def energy(q):
                    return int(q['n'])*float(q[k] or 0)**2
                if not math.isclose(energy(r),energy(inside)+energy(beyond),rel_tol=1.e-9,abs_tol=1.e-10):
                    raise ValueError('Mismatched partition of endpoint energy.')
        all_rows.extend(dict(case=case,**r) for r in raw)
    dest.mkdir(parents=True,exist_ok=True)
    table(dest/'seam_planes.csv',all_rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--reference',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest,cfg.reference)
