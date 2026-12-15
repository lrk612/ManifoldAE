"""Audit the fixed field models, actual switch paths and paired noise draws."""
from collections import defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean
from struct import pack

from report import rows,table


RESULTS = Path(__file__).resolve().parent/'results'
DIMS = {'lo':1,'cylinder':1,'ks':2,'fhn_stable':1}
SEEDS = ('11','17','23')
ARMS = ('frozen','replay','collar')
GATES = ('original','fitted')
DRAW = ('20261129','9571','9572')
KEY = ('name','seed','phase','k')
CONFIG = KEY+('arm','gate')
IDS = ('trajectory','observations','projection')
META = CONFIG+IDS+('weight','pairs','target','source','target_bad','steps','alpha')
COUNTS = ('frames','covered','overlap','double_ok','unavailable','failed','switches',
          'both_ok','inside','safe','worst_left')


def check(ok,where):
    if not ok:
        raise ValueError(f'Unpaired field results: {where}')


def key(r,cols):
    return tuple(r[k] for k in cols)


def index(batch,cols,expected,where):
    lookup = {key(r,cols):r for r in batch}
    check(len(lookup)==len(batch) and set(lookup)==set(expected),where)
    return lookup


def support(r):
    n,h,u,v,a,b,s,i,j,t = map(int,key(r,COUNTS[:-1]))
    check(0<=u<=n and 0<=v<=min(h,u) and 0<=a<=b<=n and n-b<=h<=n-a and
          0<=t<=min(i,j)<=max(i,j)<=s<n and t>=i+j-s and
          (not s or (0<=int(r['worst_left'])<n-1 and 0<=float(r['worst_error'])<float('inf'))),
          ('support',r['name']))


def path_cases(row,edges,score):
    """Rebuild the endpoint labels and both policy summaries before selecting cases."""
    loc = key(row,CONFIG)
    n = int(row['frames'])
    check(key(row,META+('frames','switches','both_ok'))==key(score,META+('frames','switches','both_ok'))
          and len(edges)==2*int(row['switches']) and all(key(e,META)==key(row,META) for e in edges),loc)
    original = None
    for policy in ('line','hermite'):
        batch = sorted((e for e in edges if e['policy']==policy),key=lambda e:int(e['index']))
        check(len(batch)==int(row['switches']) and len(batch)==len({e['index'] for e in batch}),loc)
        if not batch:
            continue
        common = [key(e,('index','left','right','endpoint_error','endpoint_gap','endpoint_ok',
                         'endpoint_in_band','owner_fail','fail_in_band','arc_delta')) for e in batch]
        check(original is None or original==common,loc)
        original = common
        owner,prev = [],int(batch[0]['left'])
        for e in batch:
            i,a,b = map(int,key(e,('index','left','right')))
            check(len(owner)<=i<n-1 and a==prev and a!=b and 0<=min(a,b)<=max(a,b)<int(row['k'])
                  and int(e['endpoint_ok'])==(float(e['endpoint_error'])<=.05)
                  and 0<=int(e['unresolved'])<=int(e['changes'])
                  and int(e['tie_fail'])==(float(e['tie_error'] or 0)>.05)
                  and (not e['width'] or 0<=float(e['width'])<=1),loc)
            owner.extend([a]*(i+1-len(owner)))
            prev = b
        owner.extend([prev]*(n-len(owner)))
        check(sha256(pack(f'<{n}q',*owner)).hexdigest()==score['owner'],loc)
        for src,dst in [('endpoint_ok','both_ok'),('endpoint_in_band','inside'),('owner_fail','owner_fail')]:
            check(sum(int(e[src]) for e in batch)==int((score if dst=='inside' else row)[dst]),loc)
        check(sum(int(e['endpoint_ok'])*int(e['endpoint_in_band']) for e in batch)==int(score['safe'])
              and abs(max(float(e['endpoint_error']) for e in batch)-float(score['worst_error']))<3.e-6
              and max(float(e['arc_delta']) for e in batch)==float(row['arc_delta_max']),loc)
        for k in ('changes','unresolved','third','false_handoff','tie_fail'):
            check(sum(int(e[k]) for e in batch)==int(row[policy+'_'+k]),loc)
        for k,fn in [('tie_error',max),('tie_gap',max),('width',min)]:
            ref = row[policy+'_'+k+('_min' if fn==min else '_max')]
            check(fn((float(e[k]) for e in batch if e[k]),default=None)==(float(ref) if ref else None),loc)
        # Keep at most five distinct examples per policy, all native columns intact.
        selected = {}
        for k,fn in [('endpoint_error',max),('tie_error',max),('tie_gap',max),('width',min),
                     ('arc_delta',max)]:
            case = fn((e for e in batch if e[k]),key=lambda e:float(e[k]),default=None)
            if case:
                selected[case['index']] = case
        yield from selected.values()


def fields(root,base):
    coverage = index(rows(RESULTS/'echo_coverage.csv'),KEY,base,'coverage')
    scores,paths,cases = {},[],[]
    for name,seed,phase in product(DIMS,SEEDS,('diffusion','clean')):
        folder = root/'spanField'/f'{name}_{seed}_{phase}'
        keys = [q for q in base if q[:3]==(name,seed,phase)]
        expected = [q+(a,g) for q,a,g in product(keys,ARMS,GATES)]
        group = index(rows(folder/'scores.csv'),CONFIG,expected,folder)
        for q,r in group.items():
            ref,old = base[q[:4]],group[q[:-1]+('original',)]
            support(r)
            fixed = ('owner','weight','hard','failed','unavailable','switches','both_ok','worst_error',
                     'worst_left','worst_owner','pairs','target','source','target_bad')
            check(key(r,IDS+('frames',))==key(ref,IDS+('frames',)) and key(r,fixed)==key(old,fixed) and
                  all(int(r[t])>=int(old[t]) for t in ('overlap','covered','double_ok','inside','safe')) and
                  len(r['weight'])==64 and int(r['steps'])==(0 if r['arm']=='frozen' else 3000) and
                  r['pairs']==r['target' if r['arm']=='collar' else 'source'] and
                  0<float(r['alpha'])<=1 and (r['gate']=='fitted' or float(r['alpha'])==1.)
                  and all(0<=float(r[m])<float('inf') for m in ('soft','hard')),q)
            if q[-2:]==('frozen','original'):
                check(r['weight']==ref['weight'] and key(r,COUNTS)==key(coverage[q[:4]],COUNTS) and
                      all(abs(float(r[m])-float(ref[m+'_nrmse']))<=3.e-6 for m in ('soft','hard')),q)
        plans = index(rows(folder/'path.csv'),CONFIG,(q for q in expected if q[-2]!='replay'),folder)
        events = defaultdict(list)
        for e in rows(folder/'edges.csv'):
            check(key(e,CONFIG) in plans,folder)
            events[key(e,CONFIG)].append(e)
        for q,r in plans.items():
            cases.extend(path_cases(r,events[q],group[q]))
        scores.update(group)
        paths.extend(plans.values())
    return scores,paths,cases


def draws(root,base,scores):
    keys = [q for q in base if q[2]=='diffusion']
    old = index(rows(RESULTS/'echo_basis_draws.csv'),KEY+('draw','readout'),
                (q+(d,m) for q,d,m in product(keys,DRAW,('soft','hard'))),'echo draws')
    models,samples = [],[]
    for name,seed,arm in product(DIMS,SEEDS,ARMS):
        folder = root/'spanDraw'/f'{name}_{seed}_{arm}'
        group = [q for q in keys if q[:2]==(name,seed)]
        records = index(rows(folder/'scores.csv'),('k',),((q[-1],) for q in group),folder)
        batch = index(rows(folder/'samples.csv'),('k','draw','readout'),
                      product((q[-1] for q in group),DRAW,('soft','hard')),folder)
        for q in group:
            row,ref,field = records[q[-1],],base[q],scores[q+(arm,'fitted')]
            meta = ('name','seed','k','d','arm','weight','alpha','clock','adapt_steps')
            fields = ('name','seed','k','arm','weight','alpha','trajectory','frames','switches',
                      'both_ok','unavailable','failed')
            original = ('d','clock','n_test','projected_floor','retained')
            check(key(row,fields)==key(field,fields) and key(row,original)==key(ref,original)
                  and row['adapt_steps']=='5000'
                  and abs(float(row['worst_error'])-float(field['worst_error']))<3.e-5,q)
            for mode in ('soft','hard'):
                check(abs(float(row[mode+'_nrmse'])-float(field[mode]))<=3.e-6 and
                      0<=float(row[mode+'_delta'])<=1.e-8,q)
                values = []
                for d in DRAW:
                    v,baseline = batch[q[-1],d,mode],old[q+(d,mode)]
                    attrs = ('target','initial','noise64','n','n_truth','steps')
                    check(key(v,meta)==key(row,meta) and key(v,attrs)==key(baseline,attrs)
                          and key(baseline,('weight','clock','projection','observations'))==
                          key(ref,('weight','clock','projection','observations'))
                          and 0<=float(v['w1'])<float('inf'),(q,d,mode))
                    values.append(float(v['w1']))
                    samples.append(v)
                row[mode+'_w1'] = mean(values)
            models.append(row)
    return models,samples


def cylinder(root,scores):
    batch = rows(root/'spanCylinder/cylinder/summary.csv')
    ks,rates = ('2','4'),('1','2','4','8')
    data = index(batch,('seed','k','gate','rate'),product(SEEDS,ks,GATES,rates),'Cylinder rates')
    ids = IDS+('coarse','dense','coarse_max_abs')
    check(batch[0]['coarse_max_abs']=='0.0' and
          all(len(batch[0][k])==64 for k in ('coarse','dense')),'native replay')
    for (seed,k,g,rate),r in data.items():
        ref = scores['cylinder',seed,'diffusion',k,'frozen',g]
        support(r)
        check(key(r,CONFIG+IDS+('weight','alpha'))==key(ref,CONFIG+IDS+('weight','alpha'))
              and key(r,ids)==key(batch[0],ids) and int(r['frames'])==99*int(rate)+1
              and int(r['dt'])*int(rate)==200,r['name'])
        fixed = ('owner','switches','both_ok','failed','unavailable','gap_max','worst_error')
        check(key(r,fixed)==key(data[seed,k,'original',rate],fixed),(seed,k,g,rate))
        if rate=='1':
            fields = COUNTS+('owner','candidates')
            check(key(r,fields)==key(ref,fields),(seed,k,g))
    parity = rows(root/'spanParity/cylinder/summary.csv')
    parts = ('all','core','solid_edge','mixed','fluid')
    groups = defaultdict(list)
    replay = []
    for r in parity:
        check(r['name']=='cylinder' and key(r,ids)==key(batch[0],ids),'parity identity')
        if r['kind']=='support':
            replay.append(r)
        else:
            groups[key(r,('kind','split','half_spacing','seed','k'))].append(r)
    checks = index(replay,('seed','k','gate','region'),product(SEEDS,ks,GATES,('all','fluid')),'replay')
    for (seed,k,g,region),r in checks.items():
        support(r)
        ref = data[seed,k,g,'8']
        fixed = ('frames','weight','alpha','switches','inside','overlap')
        check(key(r,fixed)==key(ref,fixed) and (region=='fluid' or key(r,COUNTS)==key(ref,COUNTS)),
              (seed,k,g,region))
    splits = dict(train=4096,original=100,test=793,even=397,odd=396)
    expected = {('projection',s,'','',''):n for s,n in splits.items()}
    for op,s,dt in product(('midpoint','neighbor_gap'),('even','odd'),('25','50')):
        expected[op,s,dt,'',''] = 395 if s=='even' else (396 if dt=='25' else 394)
    for seed,k,s in product(SEEDS,ks,('even','odd')):
        expected['owner',s,'',seed,k] = splits[s]
    check(set(groups)==set(expected),'parity groups')
    for group,records in groups.items():
        check(len(records)==5 and {r['region'] for r in records}==set(parts),group)
        total, = [r for r in records if r['region']=='all']
        for r in records:
            check(int(r['frames'])==expected[group] and 0<=int(r['above_05'])<=expected[group]
                  and 0<=float(r['energy_share'])<=1+1.e-10 and
                  float(r['min_error'])<=float(r['nrmse'])+1.e-9<=float(r['max_error'])+2.e-9
                  and (not r['seed'] or r['weight']==data[r['seed'],r['k'],'original','8']['weight']),group)
        check(sum(int(r['pixels']) for r in records)==40000 and
              abs(sum(float(r['energy_share']) for r in records)-2*float(total['energy_share']))<1.e-8 and
              abs(sum(float(r['contribution'])**2 for r in records)-2*float(total['nrmse'])**2)<1.e-8,group)
    return batch,parity


def collect(root,dest):
    cohort = [(name,s,phase,str(f*DIMS[name])) for name,s,phase,f in
              product(DIMS,SEEDS,('diffusion','clean'),(2,4))]
    base = index(rows(RESULTS/'echo_basis.csv'),KEY,cohort,'echo basis')
    scores,paths,cases = fields(root,base)
    models,samples = draws(root,base,scores)
    native,parity = cylinder(root,scores)
    out = dict(field=list(scores.values()),path=paths,path_cases=cases,draw=models,
               draws=samples,cylinder=native,parity=parity)
    for name,batch in out.items():
        table(dest/f'span_{name}.csv',batch)
    return out
