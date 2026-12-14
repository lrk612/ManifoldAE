"""Pair finite-step failures with visible gate ties on two interpolation paths."""
import argparse
from itertools import product
import math
from pathlib import Path

from regression_report import CASES,KS,LORENZ,STUDIES
from domain_report import compare
from report import HERE,rows,table


TAGS = ('base',*STUDIES['AS'],*STUDIES['AU'])
NOISY = ('base','edges',*STUDIES['AU'])
POLICIES = ('line','hermite')
ENDPOINTS = ('switches','inside','fail','fail_inside','only_outside','failed_owner')
TIES = ('valid','interrupted','tie_fail','endpoint_only','tie_only','both_failed','interrupted_fail')
EXTREMA = ('tie_side','tie_gap','velocity_gap','velocity_error')


def validate(row,ref):
    counts = {k:int(row[k]) for k in ENDPOINTS+TIES}
    metrics = {k:float(v) for k,v in row.items() if k not in ('name','tag','split','policy',*counts)}
    if (min(counts.values())<0 or not all(math.isfinite(v) and v>=0 for v in metrics.values())
            or metrics['eq_error']>1.e-8):
        raise ValueError('Unresolved tie or invalid boundary statistic.')
    n,inside,fail,local,outside,owner = (counts[k] for k in ENDPOINTS)
    valid,interrupted,bad,end,tie,both,skipped = (counts[k] for k in TIES)
    if (n!=int(ref['switches']) or n!=int(ref['fixed']) or fail!=int(ref['fail'])
            or fail!=n-int(ref['both']) or fail!=local+outside or owner>local
            or owner>2*int(ref['owner_bad']) or outside>n-inside):
        raise ValueError('Endpoint counts disagree with the fixed switch audit.')
    # The original switch audit runs in float32. The bracketing pass uses float64.
    for k in ('side_max','gap_max'):
        if not math.isclose(metrics[k],float(ref[k]),rel_tol=0.,abs_tol=2.e-7):
            raise ValueError(f'Endpoint {k} changed.')
    if (valid+interrupted!=n or valid==0 or skipped>interrupted or end+tie+both>valid
            or bad!=tie+both or fail!=end+both+skipped):
        raise ValueError('Inconsistent visible or interrupted switch counts.')
    if (bool(fail)!=(metrics['side_max']>.05) or bool(bad)!=(metrics['tie_side_max']>.05)
            or metrics['gap_max']>2*metrics['side_max']+1.e-12):
        raise ValueError('Inconsistent boundary error threshold.')
    for key in EXTREMA:
        if metrics[key+'_p95']>metrics[key+'_max']:
            raise ValueError(f'Invalid {key} quantile.')
    for suffix in ('_max','_p95'):
        if (metrics['tie_gap'+suffix]>2*metrics['tie_side'+suffix]+1.e-12 or
                metrics['velocity_gap'+suffix]>2*metrics['velocity_error'+suffix]+1.e-12):
            raise ValueError('Pairwise discrepancy violates the triangle inequality.')


def noise_rows(folder,case,name,K,splits,refs,tags=NOISY):
    records = rows(folder/'noise.csv')
    data = {(r['split'],r['tag']):r for r in records}
    if len(data)!=len(records) or set(data)!=set(product(splits,tags)):
        raise ValueError('Unpaired perturbation results.')
    for (index,split),tag in product(enumerate(splits),tags):
        r = data[split,tag]
        s = refs[case,split,tag]
        compare(r,data[split,'base'],'name n flips seed scale')
        n = int(s['n'])
        if (r['name']!=name or n!=int(r['n']) or int(r['seed'])!=20261227+index
                or not 0<=int(r['flips'])<=2*n or not 0<float(r['scale'])<math.inf):
            raise ValueError('Noise draws or routing changed.')
        b,d,c,v,j,w,e = (float(r[k]) for k in 'bias response cross soft_v disagreement weighted_v explicit'.split())
        if (not all(math.isfinite(a) for a in (b,d,c,v,j,w,e)) or min(b,d,v,j,w,e)<0
                or e>1.e-8 or not math.isclose(b+d+c,v,rel_tol=1.e-8,abs_tol=1.e-10)
                or not math.isclose(v+j,w,rel_tol=1.e-8,abs_tol=1.e-10)
                or not math.isclose(.01*math.sqrt(b)*float(r['scale']),float(s['soft']),abs_tol=2.e-7)):
            raise ValueError('Velocity MSE or clean error mismatch.')
        yield dict(case=case,K=K,d=2,**r)


def draws(root,study,tags_expected):
    """Do not count the initial seed or duplicate evaluation splits as replications."""
    result = []
    for case,K in CASES.items():
        name = 'ks' if case.startswith('ks') else 'lorenz'
        for seed in range(9101,9105):
            block = rows(root/study/case/f'{seed}.csv')
            tags = {r['tag']:r for r in block}
            if len(block)!=len(tags_expected) or set(tags)!=set(tags_expected):
                raise ValueError('Expected exactly one result per paired generation variant.')
            for tag,r in tags.items():
                if int(r['seed'])!=seed or r['name']!=name or int(r['K'])!=K:
                    raise ValueError('Wrong initial noise or model.')
                delta = {}
                for mode in ('soft','hard'):
                    key = mode+'_w1'
                    v = float(r[key])
                    if not 0<=v<math.inf:
                        raise ValueError('Invalid W1.')
                    delta[mode+'_delta'] = v-float(tags['base'][key])
                result.append(dict(case=case,**r,**delta))
    return result


def paired(root,scores,studies,checks,noisy):
    """Join clean scores to boundary paths and antithetic perturbations."""
    source = {'base':'base',**{t:s for s,tags in studies.items() for t in tags}}
    refs = {(r['case'],r['split'],r['tag']):r for r in scores}
    if len(refs)!=len(scores):
        raise ValueError('Duplicate endpoint reference.')
    result,noise = [],[]
    for case,K in CASES.items():
        name,splits = ('ks',KS) if case.startswith('ks') else ('lorenz',LORENZ)
        noise.extend(noise_rows(root/('study'+noisy)/case,case,name,K,splits,refs,checks[noisy]))
        data = {}
        for study,tags in checks.items():
            records = rows(root/('study'+study)/case/'boundary.csv')
            group = {(r['split'],r['tag'],r['policy']):r for r in records}
            if len(group)!=len(records) or set(group)!=set(product(splits,tags,POLICIES)):
                raise ValueError(f'Incomplete or duplicate boundary comparison for {case}.')
            for key,r in group.items():
                if key in data:
                    compare(r,data[key],' '.join(r),1.e-8)
                else:
                    data[key] = r
        for split,tag in product(splits,source):
            ref = refs.pop((case,split,tag),None)
            if (not ref or ref['name']!=name or int(ref['K'])!=K or int(ref['d'])!=2
                    or ref['study']!=source[tag]
                    or (int(ref['n']),int(ref['edges']))!=splits[split][:2]):
                raise ValueError(f'Wrong endpoint reference for {case}/{split}/{tag}.')
            for policy in POLICIES:
                row = data[split,tag,policy]
                validate(row,ref)
                # Both paths share endpoints. The roots depend on the path but not the decoder.
                endpoint = data[split,tag,'line']
                gate = data[split,'base',policy]
                if (row['name']!=name or any(row[k]!=endpoint[k] for k in ENDPOINTS+('side_max','gap_max'))
                        or any(row[k]!=gate[k] for k in ('switches','inside','valid','interrupted','eq_error'))):
                    raise ValueError('Endpoint data or gate roots changed in a paired comparison.')
                result.append(dict(case=case,K=K,d=2,**row))
    if refs:
        raise ValueError('Unexpected endpoint references.')
    return result,noise


def collect(root,dest):
    scores = [r for r in rows(dest/'regression_scores.csv') if r['tag'] in TAGS]
    studies = {s:STUDIES[s] for s in ('AS','AU')}
    checks = {'AT':('base',*STUDIES['AS']),'AV':NOISY}
    result,noise = paired(root,scores,studies,checks,'AV')
    if len(result)!=140 or len(noise)!=50:
        raise ValueError('Expected 70 matched model/split pairs on two paths and 50 noise checks.')
    table(dest/'regression_boundary.csv',result)
    table(dest/'regression_noise.csv',noise)
    table(dest/'regression_draws.csv',draws(root,'studyAW',NOISY))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=HERE/'out')
    parser.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = parser.parse_args()
    collect(cfg.root,cfg.dest)
