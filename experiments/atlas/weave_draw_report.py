"""Pair WEAVE policies on identical trajectories of the Euler sampler."""
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import product
from math import isclose,isfinite
from statistics import mean
from struct import pack

from report import HERE,rows
from slope_draw_report import DRAWS,MODES
from span_report import check
from weave_fit import POLICIES
from weave_scores import sample_sd


META = ('stem','name','data_seed','seed','phase','trial','observations','k','weight')
PARAMS = ('beta','alpha','multiplier')
PAIRS = set(product(DRAWS,MODES))


def references():
    """Anchor each sampler to its frozen checkpoint and original CPU noise bytes."""
    def read(tag):
        return rows(HERE/'results'/(tag+'.csv'))
    archive = defaultdict(list)
    for r in read('echo_merge_samples'):
        if not int(r['changed']):
            archive[r['stem']].append(r)
    for r in read('slope_samples'):
        if r['update']=='firm':
            archive[r['stem']].append(r)
    result,noise = {},{}
    for r in read('echo_merge_branches'):
        if r['phase']!='diffusion' or r['cohort']!='paired':
            continue
        label = r['stem']
        old = archive[label]
        check(label not in result and len(old)==6 and
              {(v['draw'],v['mode']) for v in old}==PAIRS,('archive',label))
        ref = {k:r[k] for k in META}
        if int(r['changed']):
            ref['weight'] = old[0]['weight']
        for k in ('switch','parameters'):
            ref[k], = {v[k] for v in old}
        for v in old:
            check(all(v[k]==ref[k] for k in META if k in v) and
                  v['base']==('firm' if int(r['changed']) else 'stress'),label)
            check(noise.setdefault(v['draw'],v['initial'])==v['initial'],('initial',label))
        result[label] = ref
    check(Counter(r['name'] for r in result.values())==
          dict(lorenz=9,klein=3,mobius=3,circle=3,sphere=3,torus=3),'diffusion cohort')
    check(len(set(noise.values()))==3 and all(len(bytes.fromhex(v))==32 for v in noise.values()),
          'initial noise hashes')
    return result,noise


def close(a,b):
    return isclose(float(a),float(b),rel_tol=1.e-9,abs_tol=1.e-10)


def audit(batch,ref,noise,policy,study):
    key = ref['stem'],policy
    check(len(batch)==6 and {(r['draw'],r['mode']) for r in batch}==PAIRS,('draws',key))
    fixed = (*META,'base','arm','policy',*PARAMS,'theta','n','steps','parameters','switch',
             'recalibrated','learned','soft_delta','hard_delta')
    first = batch[0]
    for r in batch:
        check(all(r[k]==first[k] for k in fixed) and r['initial']==noise[r['draw']] and
              0<=float(r['w1'])<float('inf'),('pair',key))
    check(all(first[k]==ref[k]==study[policy][k] for k in META) and
          first['policy']==first['base']==policy and first['arm']=='tempered' and
          first['n']=='5000' and first['steps']=='100' and first['recalibrated']=='1' and
          first['learned']=='4096' and first['parameters']==ref['parameters'] and
          0<float(first['switch'])<.99 and close(first['switch'],ref['switch']) and
          all(0<=float(first[m+'_delta'])<1.e-8 for m in MODES),('sampler',key))
    theta = tuple(float(first[k]) for k in PARAMS)
    b,a,g = theta
    check(all(map(isfinite,theta)) and b>=1 and a>=0 and 0<g<=1 and
          sha256(pack('<3d',*theta)).hexdigest()==first['theta'] and
          all(close(first[k],study[policy][k]) for k in PARAMS),('policy',key))
    if policy=='metric':
        check(theta==(1.,0.,1.),key)
    if policy in ('gain','tilt'):
        check(a==0,key)
    if policy in ('wide','full'):
        parent = study['relative' if policy=='wide' else 'graph']
        check(all(close(first[k],parent[k]) for k in PARAMS[:2]),key)
    else:
        check(g==1,key)
    return {(v['draw'],v['mode']):float(v['w1']) for v in batch}


def aggregate(info,mode,values,metric):
    # A positive difference means higher W1. SD is across paired noise draws,
    # not between models or a standard error of independent training runs.
    x = [values[d,mode] for d in DRAWS]
    y = [metric[d,mode] for d in DRAWS]
    delta = [a-b for a,b in zip(x,y)]
    check(mean(y)>0,('metric denominator',info['stem'],mode))
    return dict(**info,mode=mode,repeats=len(x),w1=mean(x),w1_sd=sample_sd(x),
                metric_w1=mean(y),delta=mean(delta),delta_sd=sample_sd(delta),relative=mean(delta)/mean(y),
                delta_min=min(delta),delta_max=max(delta),wins=sum(d<0 for d in delta))


def collect(src):
    models,noise = references()
    folder = src/'weaveDraw'
    expected = {label+'_'+policy for label in models for policy in POLICIES}
    check(len(expected)==168 and {p.parent.name for p in folder.glob('*/samples.csv')}==expected,
          'WEAVE sampling jobs')
    samples,draws = [],[]
    for label,ref in models.items():
        fitted = rows(src/'weaveStudy'/label/'summary.csv')
        study = {v['policy']:v for v in fitted}
        check(len(fitted)==len(POLICIES) and set(study)==set(POLICIES),('study',label))
        values,meta = {},{}
        for policy in POLICIES:
            batch = rows(folder/(label+'_'+policy)/'samples.csv')
            values[policy] = audit(batch,ref,noise,policy,study)
            samples.extend(batch)
            meta[policy] = {k:v for k,v in batch[0].items() if k not in ('mode','draw','initial','w1')}
        for policy,mode in product(POLICIES,MODES):
            draws.append(aggregate(meta[policy],mode,values[policy],values['metric']))
    return dict(samples=samples,draws=draws)
