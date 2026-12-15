"""Audit the independent starting points, overlap control and paired noisy inputs."""
from itertools import product

from basin_report import CASES,SEEDS,MODES,check,pair,check_samples
from echo_hold import TEST,FRESH
from echo_probe import slug
from report import rows


def intervals(r):
    n = int(r['n'])
    v = {f:int(t) for f,t in r.items() if f.endswith(('_edges','_fail','_rescued','_damaged'))}
    check(min(v.values())>=0 and (n,int(r['tracks']),int(r['edges']),v['all_edges'])==(20000,10,19990,19990),
          'Wrong trajectory dimensions')
    for field in ('edges','before_fail','after_fail','rescued','damaged'):
        union = sum(v[z+'_'+field] for z in ('both','left','right'))
        check(union==v['union_'+field] and v['all_'+field]==union+v['neither_'+field],field)
    for g in ('both','left','right','neither','union','all'):
        count,a,b,u,w = [v[g+'_'+f] for f in ('edges','before_fail','after_fail','rescued','damaged')]
        check(0<=u<=a and 0<=w<=b and a-b==u-w and a+w<=count,g)
    for side,extra in [('before','left'),('after','right')]:
        a = {k[len(side)+1:]:int(t) for k,t in r.items()
             if k.startswith(side+'_') and k.split('_')[-1] not in ('worst','soft','hard')}
        check(0<=int(r['unavailable'])<=n-a['covered']<=a['bad']<=n and
              0<=a['double_ok']<=min(a['covered'],a['overlap']) and
              a['overlap']<=n and n+a['overlap']<=a['points']<=n+(int(r['k'])-1)*a['overlap'] and
              0<=a['inside']<=a['switches']==v['both_edges']+v[extra+'_edges'] and
              a['fail']==v['both_'+side+'_fail']+v[extra+'_'+side+'_fail'],side)
    check(min(int(r['rescued']),int(r['damaged']))>=0 and
          int(r['before_bad'])-int(r['after_bad'])==int(r['rescued'])-int(r['damaged']) and
          0<=int(r['rescued'])+int(r['damaged'])<=int(r['changed'])<=n,'Point counts')


def check_hold(batch,ref,cache):
    key = ref['data_seed'],ref['seed'],ref['mode']
    arms = {(int(r['test_seed']),r['arm']):r for r in batch}
    check(len(batch)==4 and set(arms)==set(product((TEST,FRESH),('metric','matched'))),key)
    control = arms[TEST,'metric']
    check(all(control[k]==ref[k] for k in control if k not in ('test_seed','width')),key)
    # Changing the width cannot change the actual predictions or the switched edges.
    mutable = {'arm','width','after_overlap','after_double_ok','after_points','after_inside',
               'after_band_active','after_band_components','after_band_off_main'}
    for draw in (TEST,FRESH):
        a,b = arms[draw,'metric'],arms[draw,'matched']
        for r in (a,b):
            check(all(r[k]==ref[k] for k in ('name','data_seed','seed','mode','trial','weight','k'))
                  and all(0<=float(r[k])<float('inf') for k in ('before_soft','before_hard','soft',
                          'hard','before_worst','after_worst')) and len(r['observations'])==64,key)
            intervals(r)
            pair(cache,(key[0],draw),r['observations'])
        check(float(a['width'])==.5 and 0<float(b['width'])<float('inf') and
              b['after_overlap']==b['before_overlap'] and
              all(a[k]==b[k] for k in a if k not in mutable),key)
    check(control['observations']!=arms[FRESH,'metric']['observations'],'Reused held-out inputs')


def check_noise(batch,ref,cache):
    key = ref['data_seed'],ref['seed']
    first = batch[0]
    clock = float(first['switch'])
    times = ((clock+.99)/2,.95,.98,.99)
    adapters = ('constant','tempered')
    policies = ('prior',*adapters)
    index = {(float(r['time']),r['adapter'],r['policy']):r for r in batch}
    check(0<clock<=.95 and len(batch)==len(index)==24 and
          set(index)==set(product(times,adapters,policies)),key)
    variable = ('time','adapter','policy','changed','confidence','occupied','soft','hard')
    for r in batch:
        check(all(r[f]==first[f] for f in r if f not in variable) and
              1<=int(r['occupied'])<=int(ref['k']) and 0<=int(r['changed'])<=5000 and
              (r['policy']!='prior' or int(r['changed'])==0) and
              0<float(r['confidence'])<=1 and
              all(0<=float(r[f])<float('inf') for f in ('soft','hard')),key)
    check(all(first[k]==ref[k] for k in ('name','seed','data_seed','trial','weight','scale','radius'))
          and (int(first['n']),int(first['test_seed']),int(first['learned']))==(5000,TEST,4096) and
          len(first['noise'])==len(first['observations'])==64,key)
    pair(cache,'paired_noise',first['noise'])
    pair(cache,('observations',key[0]),first['observations'])
    pair(cache,('clock',key),clock)
    for label in ('mid','end'):
        # These deltas measure weights. The per-expert output checks are in the draw logs.
        check(float(first[label+'_delta'])==0 and
              0<=float(first['independent_'+label+'_delta'])<=1.e-9 and
              0<=int(first[label+'_changed'])==int(first['independent_'+label+'_changed'])<=256,key)
    # The residual adapter vanishes at .99. Tempering also becomes the identity there.
    for adapter,policy in product(adapters,policies):
        r = index[.99,adapter,policy]
        other = index[.99,'constant','prior' if policy=='prior' else 'constant']
        check(all(r[k]==other[k] for k in variable[3:]),('Mismatched endpoint',key))


def collect(root):
    cache,hold,noise = {},[],[]
    data = [d for n,d,k in CASES if n=='lorenz']
    for d,s,m in product(data,SEEDS,MODES):
        stem = slug('lorenz',d,s,m,'refined')
        ref, = [r for r in rows(root/'echoProbe'/(stem+'.csv'))
                if r['part']=='test' and r['arm']=='metric']
        check(slug(ref['name'],ref['data_seed'],ref['seed'],ref['mode'],ref['base'])==stem,stem)
        batch = rows(root/'echoHold'/(stem+'.csv'))
        check_hold(batch,ref,cache)
        hold.extend(batch)
        if m=='diffusion':
            cases = rows(root/'echoNoise'/stem/'noise.csv')
            check_noise(cases,ref,cache)
            noise.extend(cases)
            for tag,arm in [('echoDraw','metric'),('echoTime','tempered')]:
                samples = rows(root/tag/stem/'samples.csv')
                check_samples(samples,cache,(str(d),str(s)))
                for r in samples:
                    if tag=='echoTime':
                        check(r['weight']==ref['weight'] and r['trial']==ref['trial'],stem)
                    check(r['arm']==arm and all(r[f]==ref[f] for f in ('name','data_seed','seed'))
                          and all(0<=float(r[f])<=1.e-9 for f in ('soft_delta','hard_delta')),stem)
    check(len(hold)==72 and len(noise)==216 and
          len(list((root/'echoHold').glob('*.csv')))==18 and
          len(list((root/'echoNoise').glob('*/noise.csv')))==9,'Unexpected control runs')
    return dict(holdout=hold,noise=noise)
