"""Validate the local Hessian diagnostics with the original coverage and sampling seeds."""
import argparse
from itertools import product
import math
from pathlib import Path

from domain_report import compare
from readout_report import aggregate
from regression_report import CASES,check_chart
from report import HERE,rows,table
from scale_report import TRAIN,draws,read
from step_report import check_score


TAGS = ('base','second','contract1','contract2','envelope1','envelope2')
SEEDS = ('20270321','20270404','20270411')
PARTS = ('end','inside','beyond','tie')


def validate(r,base,group):
    compare(r,base,'K d n switches valid end_n inside_n beyond_n tie_n',0.)
    check_score(r)
    if any(not 0<=float(v)<math.inf for k,v in r.items() if k not in ('tag','split') and v):
        raise ValueError('Nonfinite score.')
    n,s,e,i,b,t = [int(r[k]) for k in ('switches','valid','end_n','inside_n','beyond_n','tie_n')]
    if not (0<=int(r['fail'])<=n and 0<=int(r['tie_fail'])<=s<=n
            and e==4*n==i+b and t==2*s and i%2==b%2==0):
        raise ValueError('Changed directed groups.')
    for part in PARTS:
        count = int(r[part+'_n'])
        peak,rms = [r[part+'_'+k] for k in ('peak','rms')]
        if bool(count)!=bool(peak) or bool(count)!=bool(rms) or count and float(rms)>float(peak)+1.e-10:
            raise ValueError('Inconsistent directed summary.')
    energy = lambda k:int(r[k+'_n'])*float(r[k+'_rms'] or 0)**2
    if (not math.isclose(energy('end'),energy('inside')+energy('beyond'),abs_tol=1.e-9)
            or float(r['end_peak'])!=max(float(r[x+'_peak'] or 0) for x in ('inside','beyond'))):
        raise ValueError('Endpoint identity failed.')
    a = aggregate(group)
    compare(r,{k:str(v) for k,v in a.items()},' '.join(a),1.e-10)
    accepted = sum(int(u['owned'])>=3 and float(u['max_train'])<=.05 and float(u['train_rho'])<1 for u in group)
    if accepted!=int(r['accepted']):
        raise ValueError('Changed training admission.')


def collect(root,dest,reference=HERE/'results'):
    data = dict(scores=[],charts=[],draws=[])
    refs = {(r['case'],r['split']):r for r in rows(reference/'selection_scores.csv') if r['tag']=='base'}
    boundary = {(r['case'],r['split']):r for r in rows(reference/'selection_boundary.csv')
                if r['tag']=='base' and r['policy']=='hermite'}
    peaks = {(r['case'],r['split'],r['part']):r for r in rows(reference/'seam_planes.csv')
             if r['tag']=='base'}
    generated = {(r['case'],r['seed']):r for r in rows(reference/'selection_draws.csv') if r['tag']=='base'}
    for case,K in CASES.items():
        folder = root/'studyEQ'/case
        name = 'ks' if case.startswith('ks') else 'lorenz'
        splits = {'standard':1313,'bursts':8988} if name=='ks' else {s:20000 for s in SEEDS}
        raw = rows(folder/'metrics.csv')
        scores = {(r['split'],r['tag']):r for r in raw}
        if len(scores)!=len(raw) or set(scores)!=set(product(splits,TAGS)):
            raise ValueError('Missing or duplicate scores.')
        ids = list(map(str,range(K)))
        charts = read(folder/'charts.csv',split=splits,tag=TAGS,expert=ids)
        for split,tag in product(splits,TAGS):
            group = []
            for expert in ids:
                u = charts[split,tag,expert]
                v = charts[split,'base',expert]
                check_chart(u,{**u,**{k:v[k] for k in ('owned','train_support','test_support')}})
                compare(u,charts[next(iter(splits)),tag,expert],TRAIN,1.e-8)
                group.append(u)
            r = scores[split,tag]
            if int(r['n'])!=splits[split] or int(r['K'])!=K or int(r['d'])!=2:
                raise ValueError('Changed model or split.')
            validate(r,scores[split,'base'],group)
            if tag=='base' and (case,split) in refs:
                keys = 'switches fail test_bad cross_bad train_bad accepted'
                compare(r,refs[case,split],keys,0.)
                compare(r,refs[case,split],'soft hard',2.e-7)
                compare(r,boundary[case,split],'valid tie_fail',0.)
                for k in PARTS:
                    p = peaks[case,split,k]
                    compare(r,{k+'_'+s:p['full_'+s] for s in ('peak','rms')},
                            k+'_peak '+k+'_rms',1.e-8)
            data['scores'].append(dict(case=case,**r))
            data['charts'].extend(dict(case=case,**q) for q in group)
        for r in draws(root,case,name,K,TAGS,'ER',range(9301,9305)):
            if r['tag']=='base':
                compare(r,generated[case,r['seed']],'soft_w1 hard_w1',1.e-8)
            data['draws'].append(r)
    dest.mkdir(exist_ok=True,parents=True)
    for key,batch in data.items():
        table(dest/f'metric_{key}.csv',batch)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
