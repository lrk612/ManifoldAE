"""Verify matching gates, starts and trial grids across the derivative ablations."""
import argparse
from collections import defaultdict
from itertools import product
import math
from pathlib import Path

from arc_report import grid,paired
from edge_report import roots,scores
from jet_audits import CASES,CONTROLS,KS,LORENZ,MAIN,PLANE
import jet_audits
import jet_detect_report
import jet_mesh_report
from report import HERE,rows,table


CLOUD = ('base','cloud_value','cloud_plane','cloud_joint')
TAGS = (*CONTROLS,*PLANE[1:],*CLOUD[1:])
SAMPLED = (*MAIN,*PLANE[1:],*CLOUD[1:])


def combine(a,b,c,linear=None):
    output = paired(paired(a,b),c)
    if linear is not None:
        output = paired(output,[dict(r,tag='line_'+r['tag']) if r['tag']!='base' else r for r in linear])
    return output


def handoffs(data,checks,held,tags,K):
    validated = scores(data,held,tags,K)
    idx = grid(data,'split tag',product(held,tags))
    for (s,t),r in idx.items():
        ref = idx[s,'base']
        if (any(r[f]!=ref[f] for f in ('tie_fail','shared_fail'))
                or not 0<=int(r['shared_fail'])<=int(r['shared'])
                or not all(0<=float(r[f])<1.e-5 for f in ('soft_check','noisy_check'))
                or not all(0<=float(r[f])<math.inf for f in ('soft','hard'))):
            raise ValueError('Inconsistent protected handoff or inference.')
    sizes = {(s,f):int(idx[s,'base'][f]) for s in held for f in ('shared','tie')
             if int(idx[s,'base'][f])}
    combined = {key:dict(split=key[0],part=key[1],n=n) for key,n in sizes.items()}
    for group,models in zip(checks,(MAIN,PLANE,CLOUD)):
        log = grid(group,'split part',sizes)
        for key,r in log.items():
            if any(int(r[f])!=sizes[key] for f in ('n',*models[1:])):
                raise ValueError('Incomplete pointwise overlap audit.')
            combined[key].update({t:r[t] for t in models[1:]})
    return validated,combined.values()


def directions(data,held):
    tags = (*MAIN,*PLANE[1:])
    idx = grid(data,'split tag',product(held,tags))
    for (s,t),r in idx.items():
        ref = idx[s,'base']
        n,good,lost,saved = (int(r[f]) for f in ('n','certified','lost','rescued'))
        old = int(ref['certified'])
        expected = dict(standard=656,bursts=4280,val_bursts=4280).get(s,9990)
        if (any(r[f]!=ref[f] for f in ('points','support','n','share'))
                or int(r['points'])!=expected or not 0<n<=int(r['support'])
                or not 0<float(r['share'])<=1. or not 0<=lost<=old<=n-saved<=n
                or good!=old-lost+saved or (t=='base' and (lost or saved))):
            raise ValueError('Inconsistent held-out plane membership or counts.')
        a,b,h,m = [float(r[f]) for f in ('along','across','worst','maximum')]
        if not (0<=min(a,b)<=max(a,b)<=h+1.e-10 and h<=min(m,math.hypot(a,b))+1.e-10
                and m<math.inf and (m<1.)==(n==good)):
            raise ValueError('Inconsistent derivative norms.')
    return data


def fitted(data,K):
    idx = grid(data,'expert tag',product(map(str,range(K)),CLOUD[1:]))
    for (k,t),r in idx.items():
        ref = idx[k,CLOUD[1]]
        n,v = int(r['points']),int(r['valid'])
        if (any(r[f]!=ref[f] for f in ('points','valid','share','rms'))
                or int(r['d'])!=2 or not 0<v<=n or not 0<float(r['share'])<=v/n+1.e-10
                or not all(0<=float(r[f])<math.inf for f in ('rms','updated','change'))):
            raise ValueError('Invalid observation-only fit.')
    return data


def collect(root,dest):
    results = defaultdict(list)
    audits,_ = jet_audits.collect(root,dest)
    jet_detect_report.collect(root,dest)
    jet_mesh_report.collect(root,dest)
    for case,K in CASES.items():
        held = KS if case.startswith('ks') else LORENZ
        def get(job,key):
            return rows(root/('study'+job)/case/(str(key)+'.csv'))
        def add(name,records):
            results[name].extend(dict(case=case,**r) for r in records)
        full = (*TAGS,*('line_'+t for t in MAIN[1:]))
        train = paired(get('KK','roots'),get('KV','roots'))
        test = combine(*(get(j,'roots') for j in ('KE','KP','LA','KI')))
        add('roots',roots(train,('train',),(*CONTROLS,*PLANE[1:]),K,4))
        add('roots',roots(test,held,full,K,16))
        metrics = combine(*(get(j,'scores') for j in ('KD','KO','KZ','KH')))
        checks = [get(j,'overlap') for j in ('KL','KT','LB')]
        validated,points = handoffs(metrics,checks,held,full,K)
        lookup = {(r['split'],r['tag']):r for r in audits if r['case']==case}
        for r in validated:
            replay = lookup.get((r['split'],r['tag']))
            if replay and (replay['points']!=int(r['support']) or replay['after']!=int(r['secants'])):
                raise ValueError('Evaluation and independent audit differ.')
        add('scores',validated)
        add('overlap',points)
        add('plane',directions(get('KW','plane'),held))
        add('cloud',fitted(get('KX','cloud'),K))
        for seed in range(9501,9505):
            logs = combine(get('KG',seed),get('KR' if seed<9503 else 'KS',seed),
                           get('LC' if seed<9503 else 'LD',seed))
            grid(logs,'tag',[(t,) for t in SAMPLED])
            if any(int(r['seed'])!=seed or int(r['K'])!=K or not 0<=float(r[q])<math.inf
                   for r in logs for q in ('soft_w1','hard_w1')):
                raise ValueError('Unpaired generation.')
            add('samples',logs)
    for label,records in results.items():
        table(dest/f'jet_{label}.csv',records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
