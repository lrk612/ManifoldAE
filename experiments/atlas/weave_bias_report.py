"""Pair pathwise bias measurements with the unperturbed 16x physical switches."""
from collections import defaultdict
from hashlib import sha256
from itertools import product
from math import inf,isclose
import re

from report import rows
from slope_bias_report import validate,witness
from slope_pair_report import unique,key
from weave_bias import POLICIES,SEEDS,TEST
from weave_flow_report import CONFIG,THETA,archive


DIRECTIONS = (('0','none'),*product(map(str,SEEDS),('outside','inside','full')))
META = CONFIG+THETA+('grid','policy')
BIAS = ('scope','bias_seed','noise','amplitude','bias')


def check(ok,where):
    if not ok:
        raise ValueError(f'Unpaired WEAVE offset: {where}')


def audit(batch,cases,refs,biases):
    data = unique(batch,('policy','bias_seed','noise'))
    examples = unique(cases,('policy','bias_seed','noise'))
    stem = refs['metric','16']['stem']
    check(set(data)=={(p,*q) for p,q in product(POLICIES,DIRECTIONS)} and
          set(examples)=={(p,*q) for p,q in product(POLICIES,DIRECTIONS[1:])},stem)
    for (p,seed,noise),r in data.items():
        loc = stem,p,seed,noise
        ref = refs[p,'16']
        # Pair distinct directions separately, even when their subspace is the same.
        validate(dict(r,update=p),dict(ref,update=p),biases[seed])
        check(key(r,META)==key(ref,META) and r['scope']=='one_per_path' and
              r['test_seed']==str(TEST) and int(r['n'])==319850 and int(r['edges'])==319840,loc)
        n,k,un,b,m,q = map(int,key(r,('n','k','unavailable','bad','overlap','covered')))
        check(0<=un<=n-q<=b and b+q-n<=m and n+m<=int(r['points'])<=n+(k-1)*m and
              float(r['hard'])**2+1.e-12>=.05**2*b/n,loc)
        s,a,c,f,g = map(int,key(r,('switches','parent_switches','child_switches','parent_fail','child_fail')))
        check(s==a+c and 0<=f<=a and 0<=g<=c and
              f+g==int(r['fail'])<=int(r['all_fail'])<=min(n-10,2*b+f+g) and
              int(r['all_fail'])>=b-10 and int(r['inside'])<=m,loc)
        count = int(r['compound_1x'])
        check(0<=count<=s//2 and int(r['gate_checked'])==n and
              int(r['root_checked'])==39*(s+count) and re.fullmatch('[0-9a-f]{64}',r['root_hash'])
              and all(0<=float(r[f])<=1.e-8 for f in ('gate_delta','root_delta'))
              and 0<=float(r['tie_side_max'])<inf and
              (float(r['tie_side_max'])>.05)==(int(r['tie_fail'])>0),loc)
        if noise=='none':
            check(r['bias']==sha256(bytes(10*64*8)).hexdigest() and r['root_hash']==ref['root_hash']
                  and r['compound_1x']==refs[p,'1']['compound'] and
                  isclose(float(r['tie_side_max']),float(ref['tie_side_max']),abs_tol=1.e-10),loc)
        else:
            v = examples[p,seed,noise]
            check(key(r,META+BIAS)==key(v,META+BIAS),loc)
            witness(dict(v,update=p),dict(r,update=p))
    # Recovery and degradation are measured against the same physical targets.
    for seed,noise in DIRECTIONS:
        a,b = [data[p,seed,noise] for p in POLICIES]
        check(a['bias']==b['bias'] and a['unavailable']==b['unavailable'],(stem,seed,noise))
    check(len({r['bias'] for r in batch})==len(DIRECTIONS),stem)


def capacity(models):
    """Paired capacity and index lineage. Equal indices do not imply equal learned charts."""
    groups = defaultdict(dict)
    for stem,r in models.items():
        group = groups[key(r,('data_seed','seed','trial'))]
        check(r['phase'] not in group and len(r['parents'].split())==int(r['k']),stem)
        group[r['phase']] = r
    labels = {}
    for site,pair in groups.items():
        check(set(pair)=={'clean','diffusion'},site)
        a,b = pair['clean'],pair['diffusion']
        for r in pair.values():
            labels[r['stem']] = dict(matched_k=int(a['k']==b['k']),
                                     matched_lineage=int(a['parents']==b['parents']))
    return labels


def collect(src):
    models,_ = archive()
    labels = capacity(models)
    folder = src/'weaveBias'
    for file in ('summary.csv','cases.csv'):
        check({p.parent.name for p in folder.glob('*/'+file)}==set(models),file)
    out = dict(bias=[],bias_cases=[])
    biases = defaultdict(dict)
    for stem,ref in models.items():
        refs = unique(rows(src/'weaveFlow'/stem/'summary.csv'),('policy','grid'))
        for p in POLICIES:
            record = refs[p,'16']
            check(record['stem']==stem and record['weight']==ref['weight'] and
                  record['observations']==ref['observations'] and record['k']==ref['k'] and
                  record['parents']==ref['parents'],stem)
        batch,cases = [rows(folder/stem/f) for f in ('summary.csv','cases.csv')]
        audit(batch,cases,refs,biases)
        out['bias'].extend(dict(r,**labels[stem]) for r in batch)
        out['bias_cases'].extend(dict(r,**labels[stem]) for r in cases)
    return out
