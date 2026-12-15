"""Audit paired gate diagnostics against the original covers and trajectories."""
from itertools import product
from math import isclose,isfinite

import torch

from basin_report import CASES,MODES,SEEDS,check,pair
from echo_case import decision,verify
from echo_gate import penalty
from echo_probe import slug
from report import HERE,rows


def archive(name):
    return rows(HERE/'results'/f'{name}.csv')


def key(r):
    return r['data_seed'],r['seed'],r.get('phase',r.get('mode'))


def baseline(r,flow,rec):
    # The original radius used the training cloud in single precision.
    match = dict(n='frames',observations='tracks',before_bad='failed',k='k',
                 before_top_active='active')
    for field in ('switches','fail','inside','points','covered','overlap','double_ok'):
        match['before_'+field] = field
    check(all(r[k]==flow[v] for k,v in match.items()) and r['prior']==rec['logits']
          and r['observations']==rec['observations'] and r['trial']==rec.get('trial','0')
          and all(isclose(float(r['before_'+v]),float(rec[v]),rel_tol=1.e-7)
                  for v in ('soft','hard')),('Baseline mismatch',key(r),r['base']))


def counts(r):
    block = r['name'],key(r),r['base'],r['part'],r['arm']
    fields = ('scale','radius','before_worst','after_worst','soft','hard','before_soft',
              'before_hard','risk_mae','max_cost')
    check(all(isfinite(float(r[k])) and float(r[k])>=0 for k in fields) and
          min(float(r['scale']),float(r['radius']))>0 and float(r['max_cost'])<=1,block)
    text = ('name','mode','base','weight','part','arm','observations','prior')
    v = {k:int(a) for k,a in r.items() if k not in fields+text}
    n,k = v['n'],v['k']
    check(min(v.values())>=0 and n==dict(train=5000,mesh=4096,test=20000)[r['part']]
          and v['tracks']==(10 if r['part']=='test' else 0)
          and (v['edges']==19990 if v['tracks'] else 4*n<=v['edges']<=8*n),block)
    check(v['before_bad']-v['after_bad']==v['rescued']-v['damaged']
          and v['rescued']+v['damaged']<=v['changed']<=n
          and v['rescued']<=v['before_bad']-v['unavailable']
          and v['damaged']<=n-v['before_bad'],block)
    check(v['candidates']==v['before_points'] and v['detected']<=min(v['invalid'],v['flagged'])
          and v['invalid']+v['flagged']-v['detected']<=v['candidates'],block)
    if r['arm']=='oracle':
        check(v['detected']==v['flagged']==v['invalid'] and float(r['risk_mae'])==0,block)
    for side,only in [('before','left'),('after','right')]:
        a = {f[len(side)+1:]:t for f,t in v.items() if f.startswith(side+'_')}
        check(n-a['bad']<=a['covered']<=n-v['unavailable'] and
              a['double_ok']<=min(a['covered'],a['overlap']) and
              a['overlap']<=n and n+a['overlap']<=a['points']<=n+(k-1)*a['overlap'] and
              a['inside']<=a['switches']==v['both_edges']+v[only+'_edges'] and
              a['fail']==v['both_'+side+'_fail']+v[only+'_'+side+'_fail'],block)
        for tag,size in [('top_',n),('band_',a['points'])]:
            active,parts,out = [a[tag+f] for f in ('active','components','off_main')]
            check(1<=active<=k and 0<=parts-active<=out<=size-active,block)
    check(v['edges']==v['all_edges'],block)
    for field in ('edges','before_fail','after_fail','rescued','damaged'):
        union = sum(v[z+'_'+field] for z in ('both','left','right'))
        check(union==v['union_'+field] and v['all_'+field]==union+v['neither_'+field],block)
    for group in ('both','left','right','neither','union','all'):
        total,a,b,s,t = [v[group+'_'+f] for f in ('edges','before_fail','after_fail','rescued','damaged')]
        check(a-b==s-t and s<=a and a+t<=total,block)


def probe(root):
    rec = {(r['name'],*key(r),r['arm']):r for r in archive('basin_reconstruction')
           if r['policy']=='timed'}
    flow = {(*key(r),r['arm']):r for r in archive('basin_flow')}
    splits = {(*key(r),r['arm']):r for r in archive('island_split') if r['test_seed']=='451178'}
    for r in archive('island_reconstruction'):
        if r['arm']=='island' and r['policy']=='timed':
            rec[('lorenz',*key(r),'island')] = r
            flow[(*key(r),'island')] = splits[(*key(r),'island' if int(r['triggered']) else 'quarter')]
    result,cache,files = [],{},set()
    for (name,d,k),s,m in product(CASES,SEEDS,MODES):
        for base in (('stress','refined','island') if name=='lorenz' else ('stress',)):
            stem = slug(name,d,s,m,base)
            files.add(stem)
            batch = rows(root/'echoProbe'/(stem+'.csv'))
            parts = ('train','test' if name=='lorenz' else 'mesh')
            expected = set(product(parts,('cycle','metric','oracle')))
            check(len(batch)==6 and {(r['part'],r['arm']) for r in batch}==expected,stem)
            ref = rec[name,str(d),str(s),m,base]
            for r in batch:
                check(slug(r['name'],*key(r),r['base'])==stem and r['trial']==ref.get('trial','0')
                      and int(r['k'])==int(ref['k'] or k),stem)
                counts(r)
                pair(cache,(name,d,r['part']),(r['observations'],r['edges']))
                pair(cache,stem,(r['weight'],r['scale'],r['radius']))
                fixed = ('prior','unavailable','invalid','candidates')
                pair(cache,(stem,r['part']),tuple(v for f,v in r.items()
                                                  if f in fixed or f.startswith('before_')))
                if r['part']=='test':
                    baseline(r,flow[(*key(r),base)],ref)
            result.extend(batch)
    check(files=={p.stem for p in (root/'echoProbe').glob('*.csv')},'Unexpected probe files')
    return result


def crossing(records,ref):
    k = int(ref['k'])
    items = {(r['arm'],int(r['side']),int(r['chart'])):r for r in records}
    check(len(records)==60 and set(items)==set(product(('prior','cycle','metric'),range(2),range(k))),
          'Missing crossing diagnostics')
    numbers = ('u','v','distance','gap','error','code_gap','decoded_gap')
    typed = [dict(r,chart=int(r['chart']),side=int(r['side']),**{f:float(r[f]) for f in numbers})
             for r in records]
    verify(typed,archive('basin_case'))
    def matrix(field):
        return torch.tensor([[float(items['prior',i,j][field]) for j in range(k)]
                             for i in range(2)],dtype=torch.double)
    prior,error = matrix('logit'),matrix('error')
    for field in ('cycle','metric','error','code_gap','decoded_gap'):
        values = matrix(field)
        check(bool(torch.isfinite(values).all() and (values>=0).all()),field)
    fixed = ('first','second','u','v','distance','point','expert','cycle','metric','error',
             'code_gap','decoded_gap','test_seed')
    for arm in ('prior','cycle','metric'):
        scores = prior if arm=='prior' else prior-penalty(matrix(arm))
        for expected in decision(scores,error,prior.argmax(1)):
            i,j = expected['side'],expected['chart']
            row = items[arm,i,j]
            check(key(row)==key(ref) and all(row[f]==ref[f] for f in ('trial','weight','scale','radius'))
                  and all(row[f]==items['prior',i,j][f] for f in fixed)
                  and all(isfinite(float(row[f])) and isclose(float(row[f]),v,rel_tol=1.e-10,abs_tol=1.e-12)
                          for f,v in expected.items()),('Incorrect crossing decision',arm,i,j))


def collect(root):
    data = probe(root)
    case = rows(root/'echoCase/case.csv')
    ref, = [r for r in data if key(r)==('452001','23','diffusion') and
            r['base']=='refined' and r['part']=='test' and r['arm']=='metric']
    crossing(case,ref)
    return dict(probe=data,case=case)
