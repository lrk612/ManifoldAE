"""Audit paired pathwise biases on the held-out 16x Lorenz trajectories."""
from itertools import product
from math import isclose,isfinite
import re

from report import rows,table
from span_report import check


UPDATES = ('base','firm')
NOISE = ('none','outside','inside','full')
META = ('name','stem','data_seed','seed','phase','trial','test_seed','update','weight','states','k')
COUNTS = ('n','covered','overlap','double_ok','bad','switches','inside','fail',
          'valid','interrupted','tie_fail')
SHIFTS = ('mean','p50','p95','maximum')


def validate(r,ref,biases):
    key = r['stem'],r['update'],r['noise']
    clean = r['noise']=='none'
    check(all(r[k]==ref[k] for k in META) and r['n']==ref['n'],key)
    check(re.fullmatch('[0-9a-fA-F]{64}',r['bias']) and
          float(r['amplitude'])==(0 if clean else .01) and
          biases.setdefault((r['data_seed'],r['noise']),r['bias'])==r['bias'],('bias',key))
    n,covered,overlap,double,bad,s,inside,fail,valid,interrupted,tie_fail = (
        int(r[k]) for k in COUNTS)
    check(0<=covered<=n and 0<=overlap<=n and 0<=double<=min(overlap,covered) and
          n-covered<=bad<=n and 0<=inside<=s<=n and 0<=fail<=s and
          0<=tie_fail<=valid<=s and valid+interrupted==s,key)
    changed,matched,lost,added = (int(r[k]) for k in ('changed','matched','lost','added'))
    check(0<=changed<=n and matched>0 and min(lost,added)>=0 and
          matched+lost==int(ref['valid']) and matched+added==valid,('matched',key))
    mean,p50,p95,maximum = (float(r[k]) for k in SHIFTS)
    check(0<=mean<=maximum<=1 and 0<=p50<=p95<=maximum and
          isfinite(float(r['hard'])) and float(r['hard'])>=0,('displacement',key))
    if clean:
        extra = ('edges','points','unavailable','parent_switches','child_switches',
                 'parent_fail','child_fail','all_fail')
        check(all(r[k]==ref[k] for k in COUNTS) and changed==lost==added==maximum==0 and
              all(r[k]==ref[k] for k in extra if k in r and k in ref),
              ('clean trajectory',key))


def witness(v,r):
    key = v['stem'],v['update'],v['noise']
    check(all(v[k]==r[k] for k in (*META,'noise','bias')),key)
    path,src,dst,k = (int(v[f]) for f in ('path','src','dst','k'))
    check(0<=path<10 and 0<=src<k and 0<=dst<k and src!=dst and
          all(v.get('shifted_'+f)==v[f] for f in ('path','src','dst')),('direction',key))
    a,b,d = (float(v[f]) for f in ('frame','shifted','absolute'))
    check(0<=a<=1999 and 0<=b<=1999 and 0<=d<=1 and
          isclose(abs(b-a),d,abs_tol=1.e-10,rel_tol=0) and
          isclose(d,float(r['maximum']),abs_tol=1.e-10,rel_tol=0),('maximum',key))


def collect(root,dest,flow):
    refs = {}
    for r in flow:
        if r['grid']=='16' and r['test_seed']=='451196' and r['update'] in UPDATES:
            key = r['stem'],r['update']
            check(key not in refs,('duplicate trajectory',key))
            refs[key] = r
    models = sorted({stem for stem,_ in refs})
    check(len(models)==18 and set(refs)==set(product(models,UPDATES)),'Lorenz controls')
    folder = root/'slopeBias'
    for name in ('summary.csv','cases.csv'):
        check({p.parent.name for p in folder.glob('*/'+name)}==set(models),('bias jobs',name))
    out,biases = dict(bias=[],bias_cases=[]),{}
    for stem in models:
        index = {}
        for name,part,noises in [('summary','bias',NOISE),('cases','bias_cases',NOISE[1:])]:
            batch = rows(folder/stem/(name+'.csv'))
            keys = [(v['update'],v['noise']) for v in batch]
            check(sorted(keys)==sorted(product(UPDATES,noises)),(stem,name))
            for key,v in zip(keys,batch):
                if name=='summary':
                    validate(v,refs[stem,v['update']],biases)
                    index[key] = v
                else:
                    witness(v,index[key])
            out[part].extend(batch)
    for part,batch in out.items():
        table(dest/f'slope_{part}.csv',batch)
    return out
