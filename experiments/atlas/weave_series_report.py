"""Pair all frozen series runs with their archived v7 and ECHO controls."""
from itertools import product
from math import inf,isclose
from statistics import mean

from report import HERE,rows
from slope_pair_report import key,unique
from weave_series import ARMS,COUNTS,echo


MODES = ('soft','hard')
DRAWS = tuple(map(str,echo.DRAWS))
META = ('name','group','seed','k','d','width','n_train','n_val','n_test','fit',
        'inputs','learned','weight','base','model')
PARAMS = ('beta','alpha','multiplier','train_overlap')


def check(ok,where):
    if not ok:
        raise ValueError(f'Unpaired WEAVE series: {where}')


def close(a,b):
    return isclose(float(a),float(b),rel_tol=1.e-9,abs_tol=1.e-10)


def archive():
    return (unique(rows(HERE/'results/echo_series.csv'),('name','arm','mode')),
            unique(rows(HERE/'results/echo_series_draws.csv'),('name','arm','mode','draw')))


def reconstruction(r,ref):
    loc = r['name'],r['arm'],r['mode']
    n,k = int(r['n']),int(r['k'])
    v = {f:int(r[f]) for f in COUNTS}
    check(r['n']==r['n_test'] and n>0 and min(v.values())>=0 and
          all(0<float(r[f])<inf for f in ('full','end','oracle_hard')) and
          close(r['oracle_hard'],ref['oracle_hard']) and
          (r['mode']=='soft' or float(r['oracle_hard'])<=float(r['full'])+1.e-6) and
          (r['group']!='single' or r['full']==r['end']),loc)
    for prefix in ('','metric_'):
        check(v[prefix+'better']+v[prefix+'worse']<=v[prefix+'changed']<=n,loc)
    check(0<=v['unavailable']<=n-v['covered']<=v['bad']<=n and
          v['bad']+v['covered']-n<=v['overlap']<=n and
          v['double_ok']<=min(v['overlap'],v['covered']) and
          n+v['overlap']<=v['points']<=n+(k-1)*v['overlap'],loc)
    if r['arm']=='metric':
        check(v['metric_changed']==0 and all(close(r[k],ref[k]) for k in ('full','end')) and
              key(r,('changed','better','worse'))==key(ref,('changed','better','worse')),loc)


def audit(name,raw,draws,old,prior_draws):
    rec = unique(raw,('arm','mode'))
    samples = unique(draws,('arm','mode','draw'))
    check(set(rec)==set(product(ARMS,MODES)) and set(samples)==set(product(ARMS,MODES,DRAWS)),name)
    base = rec['metric','hard']
    check(base['name']==name and base['group']==echo.GROUP[name] and base['seed']=='1'
          and base['fit']=='5000' and int(base['k'])==2*int(base['d']) and
          int(base['learned'])==64*int(base['width']) and 0<float(base['clock'])<.99,name)
    for r in raw+draws:
        p,m = r['arm'],r['mode']
        ref = old[name,'metric',m]
        check(key(r,META)==key(ref,META) and 0<=float(r['delta'])<1.e-8 and
              all(close(r[f],ref[f]) for f in ('clock','scale','radius')) and
              key(r,PARAMS)==key(rec[p,'hard'],PARAMS),(name,p,m))
    for p in ARMS:
        r = rec[p,'hard']
        b,a,u = map(float,key(r,PARAMS[:3]))
        check(1<=b<inf and 0<=a<inf and 0<u<=1 and (p!='metric' or (b,a,u)==(1.,0.,1.))
              and 0<=int(base['train_overlap'])<=int(r['train_overlap'])<=int(r['fit']),name)
        check(key(r,COUNTS)==key(rec[p,'soft'],COUNTS) and r['unavailable']==base['unavailable']
              and int(base['bad'])-int(r['bad'])==int(r['rescued'])-int(r['damaged']) and
              int(r['rescued'])+int(r['damaged'])<=int(r['metric_changed'])
              and abs(int(r['changed'])-int(base['changed']))<=int(r['metric_changed']),name)
    for (p,m,draw),r in samples.items():
        ref = prior_draws[name,'metric',m,draw]
        prior = prior_draws[name,'prior',m,draw]
        fields = ('target','noise','n','steps')
        check(key(r,fields)==key(ref,fields)==key(prior,fields) and int(r['n'])==echo.SAMPLES and
              r['steps']=='100' and 0<float(r['w1'])<inf and
              (p!='metric' or close(r['w1'],ref['w1'])),(name,p,m,draw))
    check(len({r['noise'] for r in draws})==3 and len({r['target'] for r in draws})==1,name)
    result = []
    for (p,m),r in rec.items():
        ref = old[name,'metric',m]
        prior = old[name,'prior',m]
        reconstruction(r,ref)
        values = [float(samples[p,m,s]['w1']) for s in DRAWS]
        w1 = mean(values)
        check((p!='metric' or close(w1,ref['w1'])) and
              close(mean(float(prior_draws[name,'prior',m,s]['w1']) for s in DRAWS),prior['w1']),name)
        result.append(dict(r,w1=w1,minimum=min(values),maximum=max(values),
                           prior_full=prior['full'],prior_end=prior['end'],prior_w1=prior['w1'],
                           rec_drop=100*(1-float(r['full'])/float(prior['full'])),
                           w1_drop=100*(1-w1/float(prior['w1']))))
    return result


def collect(src):
    old,draws = archive()
    folder = src/'weaveSeries'
    for file in ('scores.csv','samples.csv'):
        check({p.parent.name for p in folder.glob('*/'+file)}==set(echo.GROUP),file)
    out = dict(series=[],series_draws=[])
    for name in echo.GROUP:
        rec,samples = [rows(folder/name/f) for f in ('scores.csv','samples.csv')]
        out['series'].extend(audit(name,rec,samples,old,draws))
        out['series_draws'].extend(samples)
    return out
