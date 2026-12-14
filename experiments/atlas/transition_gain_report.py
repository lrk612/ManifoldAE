"""Check the split of directional seam errors against independent JVP and GPU results."""
import argparse
from itertools import product
import math
from pathlib import Path

from domain_report import compare
from geometry_report import TRIALS
from regression_report import CASES
from report import HERE,rows,table


SELECTION = ('base','admit','preserve')
PARTS = ('inside','beyond','tie')
COUNTS = ('n','outside','bad','bad_leak','bad_out','direct_bad','peak_src','peak_dst')


def validate(r,K):
    n = int(r['n'])
    if n==0:
        if any(v for k,v in r.items() if k not in ('n','tag','split','part')):
            raise ValueError('Metrics without points.')
        return
    if n<0 or n%2 or any(not math.isfinite(float(v)) or (float(v)<0 and 'margin' not in k)
                        for k,v in r.items() if k not in ('tag','split','part')):
        raise ValueError('Invalid directed sample or metric.')
    _,lost,bad,leak,out,direct,i,j = [int(r[k]) for k in COUNTS]
    if (max(lost,bad,direct)>n or max(leak,out)>bad or out>lost or i==j or max(i,j)>=K
            or bool(bad)!=(float(r['full_peak'])>1.)):
        raise ValueError('Invalid directed diagnostics.')
    for suffix in ['_rms','_peak']:
        full,plane,within,inv,normal = (float(r[k+suffix]) for k in
                                            ('full','plane','within','inverse','leakage'))
        if (plane>1.+1.e-9 or not math.isclose(full*full,plane*plane+within*within,abs_tol=1.e-9)
                or not abs(inv-normal)-1.e-9<=within<=inv+normal+1.e-9):
            raise ValueError('Invalid Pythagorean or triangle identity.')
    for prefix in ('','direct_'):
        def get(key):
            return float(r[prefix+key+'_peak'])
        if (get('sigma_min')<=0 or get('sigma_min')>get('sigma_max') or get('plane')>1.+1.e-9
                or get('inverse')>get('self_gain')+1.e-9
                or get('leakage')>get('plane')*get('normal_gain')+1.e-9
                or not math.isclose(get('full')**2,get('plane')**2+get('within')**2,abs_tol=1.e-9)):
            raise ValueError('Invalid direction or gain at peak.')


def index(file,tags,splits,K):
    data = rows(file)
    by = {(r['tag'],r['split'],r['part']):r for r in data}
    if len(data)!=len(by) or set(by)!=set(product(tags,splits,PARTS)):
        raise ValueError(f'Unexpected diagnostic coverage at {file}.')
    for r in data:
        validate(r,K)
        if r['n']!=by['base',r['split'],r['part']]['n']:
            raise ValueError('Changed support.')
    return by


def collect(root,dest,reference=HERE/'results'):
    records,agreement = [],[]
    full = set(SELECTION).union(*(s[0] for s in TRIALS.values()))
    planes = {(r['case'],r['tag'],r['split'],r['part']):r for r in rows(reference/'seam_planes.csv')}
    precision,events = {},{}
    for name in ('selection',*TRIALS):
        for r in rows(reference/(name+'_precision.csv')):
            precision[r['case'],r['tag'],r['split']] = r
        for r in rows(reference/(name+'_boundary.csv')):
            if r['policy']=='hermite':
                events[r['case'],r['tag'],r['split']] = r
    for case,K in CASES.items():
        test = {s for k,t,s in precision if k==case}
        train = {'train0','train1'} if case.startswith('ks') else {'train0'}
        cpu = index(root/'studyEP'/case/'gain.csv',full,test|train,K)
        gpu = index(root/'studyEA'/case/'gain.csv',SELECTION,test|train,K)
        for (tag,split,part),r in cpu.items():
            if tag in SELECTION:
                v = gpu[tag,split,part]
                if int(r['n']):
                    compare(r,v,' '.join(COUNTS),0.)
                    delta = max(abs(float(r[k])-float(v[k])) for k in r if k.endswith(('_peak','_rms')))
                    compare(r,v,' '.join(k for k in r if k.endswith(('_peak','_rms'))),1.e-7)
                    agreement.append(dict(case=case,split=split,tag=tag,part=part,max_difference=delta))
            key = case,tag,split
            if (*key,part) in planes:
                v = planes[(*key,part)]
                compare(r,v,'n',0.)
                if int(r['n']):
                    compare(r,v,'outside',0.)
                    compare(r,v,'full_peak full_rms plane_peak plane_rms',1.e-8)
                    compare(r,dict(within_peak=v['tangent_peak'],within_rms=v['tangent_rms']),
                            'within_peak within_rms',1.e-8)
            if split in test and part=='tie':
                ends = [cpu[tag,split,p] for p in PARTS[:2]]
                s = events[key]
                peak = max(float(u['full_peak'] or 0.) for u in ends)
                if (sum(int(u['n']) for u in ends)!=4*int(s['switches']) or int(r['n'])!=2*int(s['valid'])
                        or not math.isclose(peak,float(precision[key]['transition_c1_max']),abs_tol=1.e-8)):
                    raise ValueError(f'Inconsistent independent switch audit at {key}.')
            records.append(dict(case=case,**r))
    dest.mkdir(parents=True,exist_ok=True)
    table(dest/'transition_gain.csv',records)
    table(dest/'transition_gain_replay.csv',agreement)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
