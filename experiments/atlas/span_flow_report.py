"""Reconstruct the trajectory partitions from actual ODE switches, then audit both gates."""
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path

import numpy as np

from report import table,rows


LEVELS = (1,4,8,16)
ARMS = ('prior','metric')
METRICS = ('tie_side','tie_gap','velocity_gap','velocity_error')
RESULTS = Path(__file__).resolve().parent/'results'


def check(ok,location):
    if not ok:
        raise ValueError(f'Unpaired Lorenz switch audit: {location}')


def references():
    """Use the original refined heads, not echoMerge's adapted readouts."""
    def stem(r):
        return f"lorenz_{r['data_seed']}_{r['seed']}_diffusion_{r['trial']}"
    def archive(part):
        return [r for r in rows(RESULTS/(part+'.csv')) if r['name']=='lorenz'
                and r.get('phase',r.get('mode'))=='diffusion']
    ref = [r for r in archive('echo_holdout') if r['test_seed']=='451190' and r['arm']=='metric']
    branches = [r for r in archive('echo_branches') if r['stage']=='echoFlow']
    check(len(ref)==len(branches)==9 and {(v['data_seed'],v['seed']) for v in ref}
          ==set(product(('1','452001','452002'),('11','17','23'))),'cohort')
    screens = [archive('basin_'+stage) for stage in ('quarter','island')]
    result = {}
    for r in ref:
        key = stem(r)
        net, = [v for v in branches if stem(v)==key]
        parents = list(range(8))
        for screen in screens:
            g = [v for v in screen if stem(v)==key]
            check([int(v['expert']) for v in g]==list(range(len(parents))),key)
            parents += [parents[int(v['expert'])] for v in g if int(v['selected'])]
        check(net['base']=='refined' and net['weight']==r['weight'] and
              len(parents)==int(net['k'])==int(r['k']),key)
        result[key] = r,parents,net['radius']
    return result


def ledger(events,parents):
    """Reconstruct 16x owners and derive every coarse bracket from their ordered changes."""
    fine,by_key = defaultdict(list),{}
    for i,r in enumerate(events):
        path,l,h,a,b,t = [int(r[k]) for k in ('path','lo16','hi16','src','dst','third')]
        loc = path,l,h
        check(i==int(r['id']) and loc not in by_key and 0<=path<10 and
              0<=l<h<=1999*16 and l<=float(r['frame'])*16<=h and a!=b and
              0<=a<len(parents) and 0<=b<len(parents) and -1<=t<len(parents) and t not in (a,b)
              and parents[a]==int(r['parent_src']) and parents[b]==int(r['parent_dst']),loc)
        x,y = float(r['left']),float(r['right'])
        check(all(0<=float(r[f])<float('inf') for f in (*METRICS,'left','right')) and
              0<float(r['speed'])<float('inf') and 0<=float(r['eq_error'])<=1.e-8 and
              max(x,y)==float(r['tie_side']) and abs(x-y)-1.e-10<=float(r['tie_gap'])<=x+y+1.e-10
              and float(r['velocity_gap'])<=2*float(r['velocity_error'])+1.e-10,loc)
        if h==l+1:
            fine[path].append((l,a,b))
        by_key[loc] = i

    owner = np.empty((10,1999*16+1),dtype=np.int16)
    check(set(fine)==set(range(10)),'missing trajectory')
    for p,changes in fine.items():
        offset = 0
        last = None
        for l,a,b in sorted(changes):
            check(last in (None,a),(p,l))
            owner[p,offset:l+1] = a
            offset,last = l+1,b
        owner[p,offset:] = last

    layers,labels = {},[[] for _ in events]
    for grid in LEVELS:
        stride = 16//grid
        ids,hidden,compound = [],0,0
        for p in range(10):
            groups = defaultdict(list)
            for l,a,b in sorted(fine[p]):
                groups[l//stride].append((l,a,b))
            for j,g in groups.items():
                src,dst = g[0][1],g[-1][2]
                if src==dst:
                    hidden += len(g)
                    continue
                compound += len(g)>1
                lo = j*stride
                loc = (p,lo,lo+stride) if len(g)>1 else (p,g[0][0],g[0][0]+1)
                check(loc in by_key,loc)
                idx = by_key[loc]
                check((int(events[idx]['src']),int(events[idx]['dst']))==(src,dst),loc)
                ids.append(idx)
                labels[idx].append(str(grid))
        layers[grid] = [events[i] for i in ids],hidden,compound
    check(all(g and ' '.join(g)==r['levels'] for g,r in zip(labels,events)),'reused brackets')
    return owner,layers


def validate(r,layer,total):
    """Only a visible tie counts towards the worst C0 and tangent responses."""
    g,hidden,compound = layer
    visible = [v for v in g if v['third']=='-1']
    child = sum(v['parent_src']==v['parent_dst'] for v in g)
    counts = dict(switches=len(g),parent_switches=len(g)-child,child_switches=child,
                  valid=len(visible),interrupted=len(g)-len(visible),hidden=hidden,compound=compound,
                  missed=total-len(g),tie_fail=sum(float(v['tie_side'])>.05 for v in visible))
    key = r['stem'],r['arm'],r['grid']
    check(all(int(r[k])==v for k,v in counts.items()) and visible,key)
    n,e,k,m = (int(r[f]) for f in ('n','edges','k','overlap'))
    check(n==e+10 and e==19990*int(r['grid']) and 0<=m<=n and n+m<=int(r['points'])<=n+(k-1)*m
          and 0<=int(r['unavailable'])<=n-int(r['covered'])<=int(r['bad'])<=n
          and 0<=int(r['double_ok'])<=min(m,int(r['covered'])) and 0<=int(r['inside'])<=len(g)
          and 0<=int(r['parent_fail'])<=len(g)-child and 0<=int(r['child_fail'])<=child
          and int(r['parent_fail'])+int(r['child_fail'])==int(r['fail'])<=int(r['all_fail'])<=e,key)
    cases = []
    for f in METRICS:
        values = np.array([float(v[f]) for v in visible])
        worst = visible[int(values.argmax())]
        check(r[f+'_id']==worst['id'] and float(r[f+'_max'])==values.max() and
              isclose(float(r[f+'_p95']),np.quantile(values,.95),rel_tol=1.e-12,abs_tol=1.e-14),key)
        if f!='velocity_error':
            cases.append(dict(**worst,grid=r['grid'],criterion=f))
    return cases


def audit(folder,ref,parents,radius):
    summary,events = rows(folder/'summary.csv'),rows(folder/'ties.csv')
    meta = dict(stem=folder.name,phase='diffusion',**{k:ref[k] for k in
                ('name','data_seed','seed','trial','test_seed','weight','observations')})
    check(all(r['arm'] in ARMS and all(r[k]==v for k,v in meta.items()) for r in summary+events)
          and sorted((r['arm'],int(r['grid'])) for r in summary)==sorted(product(ARMS,LEVELS)),folder)
    check(len({r['states'] for r in summary})==1 and all(len(r['states'])==64 and
          list(map(int,r['parents'].split()))==parents and r['radius']==radius and
          r['k']==ref['k'] and int(r['rounding_changes'])==0 for r in summary),folder)
    cases,owners = [],{}
    for arm,prefix in zip(ARMS,('before','after')):
        owners[arm],layers = ledger([v for v in events if v['arm']==arm],parents)
        for r in summary:
            if r['arm']!=arm:
                continue
            grid = int(r['grid'])
            if grid==1:
                check(all(r[k]==ref[prefix+'_'+k] for k in ('covered','overlap','double_ok',
                          'points','bad','switches','inside','fail')) and
                      r['all_fail']==ref['all_'+prefix+'_fail'] and
                      r['unavailable']==ref['unavailable'],folder)
            cases.extend(validate(r,layers[grid],len(layers[16][0])))
    changed = owners['prior']!=owners['metric']
    for r in summary:
        if r['arm']!='metric':
            continue
        g, = [v for v in summary if v['arm']=='prior' and r['grid']==v['grid']]
        old,new,u,v = map(int,(g['all_fail'],r['all_fail'],r['rescued'],r['damaged']))
        check(g['unavailable']==r['unavailable'] and 0<=u<=old and 0<=v<=new and
              old-u==new-v and old+v<=int(r['edges']) and u+v<=2*int(r['changed']) and
              int(r['changed'])==changed[:,::16//int(r['grid'])].sum(),folder)
        if r['grid']=='1':
            check(r['changed']==ref['changed'] and r['rescued']==ref['all_rescued'] and
                  r['damaged']==ref['all_damaged'],folder)
    return summary,cases


def collect(root,dest):
    base = root/'spanFlow'
    refs = references()
    check({f.parent.name for f in base.glob('*/summary.csv')}==set(refs),'missing Lorenz runs')
    records,cases,draws = [],[],{}
    for stem,config in refs.items():
        batch,worst = audit(base/stem,*config)
        r = batch[0]
        draw = r['states'],r['observations'],r['radius']
        check(draws.setdefault(r['data_seed'],draw)==draw,stem)
        records.extend(batch)
        cases.extend(worst)
    check(len(records)==72 and len(cases)==216,'incomplete switch tables')
    table(dest/'span_flow.csv',records)
    table(dest/'span_flow_cases.csv',cases)
    return dict(flow=records,flow_cases=cases)
