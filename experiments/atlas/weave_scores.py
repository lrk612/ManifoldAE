"""Equal-system comparison on the original test collections. No real series in the ten."""
from fractions import Fraction
from itertools import product
from math import isfinite,sqrt
from statistics import mean

from report import HERE,rows
from slope_gate_report import MODEL,check
from slope_pair_report import key,unique
from weave_fit import POLICIES


MODES = ('soft','hard')
SURFACES = ('circle','sphere','torus','mobius','klein','lorenz')
FIELDS = ('ks','lo','fhn_stable','cylinder')


def sample_sd(values):
    # For 3-9 paired values, keep the variance exact until sqrt on all platforms.
    x = [Fraction(v) for v in values]
    center = sum(x)/len(x)
    return sqrt(sum((v-center)**2 for v in x)/(len(x)-1))


def endpoints(src,study):
    expected = {r['stem']:r for r in rows(HERE/'results/echo_merge_reconstruction.csv')
                if r['policy']=='timed'}
    entries = unique(study,('stem','policy'))
    checks = []
    for s,ref in expected.items():
        group = rows(src/'weaveRecon'/s/'reconstruction.csv')
        check(len(group)==len(POLICIES) and set(POLICIES)=={r['policy'] for r in group},s)
        for r in group:
            b = entries[s,r['policy']]
            check(key(b,MODEL)==key(r,MODEL) and r['states']==ref['observations'] and
                  key(r,('cohort','test_seed','n'))==key(ref,('cohort','test_seed','n')) and
                  float(r['radius'])>0 and all(0<=float(r[m])<float('inf') for m in MODES),s)
            if r['policy']=='metric' and ref['changed']=='0':
                check(all(abs(float(r[m])-float(ref[m]))<1.e-9 for m in MODES),s)
        checks.extend(group)
    check(len(checks)==49*len(POLICIES),'endpoint counts')
    return checks


def aggregate(label,mode,policy,old,rec,draw):
    n = 9 if label=='lorenz' else 3
    check(len(rec)==len(draw)==n and all(isfinite(x) and x>=0 for x in rec+draw),label)
    v,w = float(old['v7_nrmse']),float(old['v7_w1'])
    a,b = 100*(1-mean(rec)/v),100*(1-mean(draw)/w)
    return dict(name=label,mode=mode,policy=policy,models=n,
                nrmse=mean(rec),rec_sd=sample_sd(rec),rec_min=min(rec),rec_max=max(rec),
                w1=mean(draw),w1_sd=sample_sd(draw),w1_min=min(draw),w1_max=max(draw),
                v7_nrmse=v,v7_w1=w,rec_drop=a,w1_drop=b,mean_drop=(a+b)/2)


def scorecard(endpoints,generated,fields):
    references = {}
    for group,arm in [('comparison','joint'),('field_comparison','2d')]:
        for v in rows(HERE/f'results/echo_{group}.csv'):
            if v['arm']==arm:
                references[v['name'],v['mode']] = v
    by_model = unique(generated,('stem','policy','mode'))
    score = []
    for name,policy,mode in product(SURFACES+FIELDS,('metric','wide'),MODES):
        ref = references[name,mode]
        if name in SURFACES:
            selected = [r for r in endpoints if r['phase']=='diffusion' and r['cohort']=='paired'
                        and r['policy']==policy and r['name']==name]
            rec = [float(r[mode]) for r in selected]
            w1 = [float(by_model[r['stem'],policy,mode]['w1']) for r in selected]
        else:
            selected = [r for r in fields if r['phase']=='diffusion' and
                        r['policy']==policy and r['name']==name]
            rec = [float(r[mode+'_nrmse']) for r in selected]
            w1 = [float(r[mode+'_w1']) for r in selected]
            check({int(r['seed']) for r in selected}=={11,17,23} and
                  all(int(r['k'])==2*int(r['d']) for r in selected),name)
        score.append(aggregate(name,mode,policy,ref,rec,w1))
    return score


def pool(scores,series):
    for mode,policy in product(MODES,('metric','wide')):
        matched = [r for r in scores if r['mode']==mode and r['policy']==policy]
        real = [r for r in series if r['mode']==mode and r['arm']==policy]
        for pool,group,n in [('manifolds',[r for r in matched if r['name'] in SURFACES],6),
                             ('pde',[r for r in matched if r['name'] in FIELDS],4),
                             ('synthetic',matched,10),('series',real,11)]:
            check(len(group)==n==len({r['name'] for r in group}),pool)
            rec,w = [[float(r[f]) for r in group] for f in ('rec_drop','w1_drop')]
            yield dict(group=pool,mode=mode,policy=policy,n=n,rec_drop=mean(rec),w1_drop=mean(w),
                       mean_drop=(mean(rec)+mean(w))/2,rec_improved=sum(x>0 for x in rec),
                       w1_improved=sum(x>0 for x in w))


def collect(src,data):
    rec = endpoints(src,data['study'])
    comparison = scorecard(rec,data['draws'],data['field'])
    return dict(reconstruction=rec,comparison=comparison,pooled=list(pool(comparison,data['series'])))
