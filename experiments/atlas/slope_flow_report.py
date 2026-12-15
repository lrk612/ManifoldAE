"""Check paired metric-gate evaluations against the original continuous Lorenz roots."""
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path

from report import rows,table
from slope_run import JETS,comparison


ARMS = ('base','head','decoder','anchor','local','retain','guard')
SPLITS = ('451190','451196')
GRIDS = ('1','16')
FIELDS = ('tie_gap','tie_side','velocity_gap','velocity_error')
META = ('name','stem','data_seed','seed','phase','trial','update','test_seed','weight',
        'trajectory','k','parents','arm','grid')
RESULTS = Path(__file__).resolve().parent/'results'


def check(ok,where):
    if not ok:
        raise ValueError(f'Unpaired slope trajectory: {where}')


def same(a,b):
    return isclose(float(a),float(b),abs_tol=1.e-7,rel_tol=1.e-7)


def references():
    def read(tag):
        return rows(RESULTS/(tag+'.csv'))
    screens = [read('basin_'+tag) for tag in ('quarter','island')]
    transfer = [r for r in read('span_transfer') if r['test_seed']==SPLITS[0]]
    control = [r for r in read('span_control_training') if r['name']=='lorenz']
    ablation = [r for r in read('span_ablation') if r['test_seed']==SPLITS[0]]
    old,cases = {},{}
    for label,tag in [('base','span_flow'),('anchor','span_apply')]:
        for r in read(tag):
            if r['arm']=='metric' and r['grid'] in GRIDS:
                old[r['stem'],label,r['grid']] = r
        for v in read(tag+'_cases'):
            if v['arm']=='metric' and v['grid'] in GRIDS:
                cases[v['stem'],label,v['grid'],v['criterion']] = v
    result = {}
    for ref in transfer:
        if ref['update']!='base':
            continue
        stem = ref['stem']
        parents = list(range(8))
        for batch in screens:
            g = [r for r in batch if all(r[k]==ref[k] for k in ('name','data_seed','seed','phase','trial'))]
            check([int(v['expert']) for v in g]==list(range(len(parents))),stem)
            parents += [parents[int(v['expert'])] for v in g if int(v['selected'])]
        anchors = {r['update']:r for r in ablation if r['stem']==stem}
        weights = {r['update']:r['weight'] for r in transfer if r['stem']==stem}
        decoder, = {r['weight'] for r in control if r['stem']==stem}
        weights['decoder'] = decoder
        check(len(parents)==int(ref['k']) and set(weights)==set(anchors)==set(ARMS[:4]),stem)
        result[stem] = ref,parents,anchors,weights
    check(len(result)==18 and len(old)==36 and len(cases)==108,'archive')
    return result,old,cases


def validate(r,fine):
    """Check event denominators, including hidden changes and both expert families."""
    n,e,k,m = (int(r[f]) for f in ('n','edges','k','overlap'))
    s,p,c,b = (int(r[f]) for f in ('switches','parent_switches','child_switches','bad'))
    v,t,h,j,l = (int(r[f]) for f in ('valid','tie_fail','hidden','compound','missed'))
    key = r['stem'],r['test_seed'],r['update'],r['grid']
    check(n==e+10 and e==19990*int(r['grid']) and 0<=m<=n and n+m<=int(r['points'])<=n+(k-1)*m
          and 0<=int(r['unavailable'])<=n-int(r['covered'])<=b<=n and
          0<=int(r['double_ok'])<=min(m,int(r['covered'])) and 0<=int(r['inside'])<=s<=e,key)
    check(s==p+c and 0<=int(r['parent_fail'])<=p and 0<=int(r['child_fail'])<=c and
          int(r['parent_fail'])+int(r['child_fail'])==int(r['fail'])<=int(r['all_fail'])<=
          min(e,int(r['fail'])+2*b) and 0<=t<=v<=s and v>0 and v+int(r['interrupted'])==s,key)
    check(0<=j<=s and h>=0 and h!=1 and h+j<=l<=h+15*j and l==int(fine['switches'])-s and
          0<=int(r['rounding_changes'])<=20000 and r['rounding_changes']==fine['rounding_changes'],key)
    for f in FIELDS:
        check(0<=float(r[f+'_p95'])<=float(r[f+'_max'])<float('inf') and
              0<=int(r[f+'_id'])<=int(fine['switches'])+s,key)
    check((t>0)==(float(r['tie_side_max'])>.05),key)
    for f in ('soft','hard'):
        check((0<=float(r[f])<float('inf')) if r['grid']=='1' else r[f]=='',key)


def root_case(v,r,parents):
    """A reported maximum must be a visible tie on its stated physical bracket."""
    f = v['criterion']
    key = r['stem'],f,v['id']
    i,j,path,a,b = (int(v[k]) for k in ('src','dst','path','lo16','hi16'))
    x,y = float(v['left']),float(v['right'])
    check(all(v[k]==r[k] for k in META) and r[f+'_id']==v['id'] and
          float(v[f])==float(r[f+'_max']) and int(v['span_id'])>=int(v['id']),key)
    check(0<=path<10 and 0<=a<b<=16*1999 and a<=float(v['frame'])*16<=b and
          r['grid'] in v['levels'].split() and
          ((b-a==1 and v['levels'] in ('1 16','16')) or (b-a==16 and a%16==0 and v['levels']=='1')),key)
    check(i!=j and 0<=i<len(parents) and 0<=j<len(parents) and
          int(v['parent_src'])==parents[i] and int(v['parent_dst'])==parents[j] and
          v['third']=='-1' and 0<=float(v['eq_error'])<=1.e-8 and 0<float(v['speed'])<float('inf'),key)
    check(0<=min(x,y) and max(x,y)==float(v['tie_side']) and
          abs(x-y)-1.e-10<=float(v['tie_gap'])<=x+y+1.e-10 and
          float(v['velocity_gap'])<=2*float(v['velocity_error'])+1.e-10 and
          all(0<=float(v[g])<=float(r[g+'_max']) for g in FIELDS),key)


def match(r,examples,prior,prior_cases):
    # The two-grid run renumbers ties. span_id links back to the four-grid archive.
    loc = r['stem'],r['update'],r['grid']
    ref = prior[loc]
    check(r['trajectory']==ref['observations'] and all(r[k]==ref[k] for k in ref
          if k in r and not k.endswith(('_max','_p95','_id'))),loc)
    for v in examples:
        f = v['criterion']
        check(v['span_id']==ref[f+'_id'] and all(same(r[f+k],ref[f+k]) for k in ('_max','_p95')),loc)
        if f!='velocity_error':
            old = prior_cases[(*loc,f)]
            check(v['span_id']==old['id'] and all(v[k]==old[k] for k in
                  ('src','dst','path','lo16','hi16','parent_src','parent_dst','third')) and
                  all(same(v[k],old[k]) for k in (*FIELDS,'left','right','speed','frame')),loc)


def training_weights(folder,ref,known):
    jets = folder.parent.name=='slopeJFlow'
    training = folder.parents[1]/('slopeJet' if jets else 'slopeFit')
    weights = {} if jets else known.copy()
    if jets:
        def support(group):
            return [(r['expert'],r['points'],r['steps']) for r in group if r['stem']==folder.name]
        expected = support(rows(RESULTS/'span_transfer_repairs.csv'))
    for update in (comparison(ref['data_seed']) if jets else ARMS[4:]):
        file = training/(folder.name+'_'+update)/'training.csv'
        if jets or file.exists():
            group = rows(file)
            check(group and all(r['update']==update and all(r[k]==ref[k] for k in
                  ('stem','name','data_seed','seed','phase','trial','observations')) for r in group)
                  and (not jets or support(group)==expected),file)
            weights[update], = {r['weight'] for r in group}
    return weights


def audit(folder,config,old,cases,tracks):
    ref,parents,anchors,known = config
    summary,examples = rows(folder/'summary.csv'),rows(folder/'cases.csv')
    weights = training_weights(folder,ref,known)
    arms = comparison(ref['data_seed']) if folder.parent.name=='slopeJFlow' else ARMS
    def key(r):
        return r['update'],r['test_seed'],r['grid']
    check(sorted(map(key,summary))==sorted(product(arms,SPLITS,GRIDS)) and
          sorted((*key(v),v['criterion']) for v in examples)==sorted(product(arms,SPLITS,GRIDS,FIELDS)),folder)
    index = {key(r):r for r in summary}
    roots = defaultdict(list)
    for v in examples:
        roots[key(v)].append(v)
    for r in summary:
        a,t,g = key(r)
        check(all(r[k]==ref[k] for k in ('stem','name','data_seed','seed','phase','trial','k')) and
              r['arm']=='metric' and list(map(int,r['parents'].split()))==parents and
              all(len(r[k])==64 and len(bytes.fromhex(r[k]))==32 for k in ('trajectory','states','weight'))
              and weights.setdefault(a,r['weight'])==r['weight'],folder)
        pair = r['trajectory'],r['states']
        check(tracks.setdefault((r['data_seed'],t),pair)==pair,folder)
        validate(r,index[a,t,'16'])
        group = roots[key(r)]
        for v in group:
            root_case(v,r,parents)
        if t==SPLITS[0]:
            check(r['trajectory']==ref['trajectory'],folder)
            if g=='1' and a in anchors:
                base = anchors[a]
                check(all(r[f]==base[f] for f in ('bad','covered','overlap','double_ok','switches','fail','inside'))
                      and all(same(r[f],base[f]) for f in ('soft','hard')),folder)
            if r['phase']=='diffusion' and a in ('base','anchor'):
                match(r,group,old,cases)
    return summary,examples


def collect(root,dest):
    refs,old,cases = references()
    groups = [(root/'slopeFlow',refs)]
    if (root/'slopeJFlow').exists():
        groups.append((root/'slopeJFlow',refs))
    records,worst,tracks = [],[],{}
    for base,models in groups:
        for tag in ('summary','cases'):
            check({p.parent.name for p in base.glob('*/'+tag+'.csv')}==set(models),base)
        for name,config in models.items():
            batch,examples = audit(base/name,config,old,cases,tracks)
            records.extend(batch)
            worst.extend(examples)
    expected = 648 if len(groups)==2 else 504
    check(len(records)==expected and len(worst)==4*expected and len(tracks)==6
          and all(len(set(col))==6 for col in zip(*tracks.values())),'paired Lorenz trajectories')
    table(dest/'slope_flow.csv',records)
    table(dest/'slope_flow_cases.csv',worst)
    return dict(flow=records,flow_cases=worst)
