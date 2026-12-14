"""Combine signed-margin training and checks on the original crossing and switch populations."""
import argparse
import math
from pathlib import Path

from report import HERE,rows,table
from segment_report import CASES,KS,LORENZ,FRESH,indexed,read,require,same
from weld_report import soft


FIRST = ('normal','free','trace','local','ordered','smooth')
SECOND = ('normal','penalty','tie','release','refit')
TRAIN = ('normal','free','protected','trace')


def consistency(r,base):
    live = int(base['active'])
    owned = int(base['owned'])
    added,removed,good = (int(r[k]) for k in ('added','removed','handoff'))
    active,top,narrow,n = (int(r[k]) for k in ('active','owned','narrow','total'))
    require(0<=good<=removed<=live and 0<=added<=n-live and
            active==live+added-removed and top==owned+int(r['top_added'])-int(r['top_removed'])
            and 0<=top<=narrow<=active<=n and r['total']==base['total'],
            'Inconsistent coverage or gate ownership.')
    require(0<=float(r['old_mass'])<=live+1.e-7 and
            float(r['old_mass'])<=float(r['mass'])+1.e-7<=n+1.e-6,
            'Invalid joint probability mass.')


def edge(r,score,K):
    soft(score)
    require(int(score['K'])==K and int(score['d'])==2 and score['switches']==r['switches']
            and int(score['n'])+int(score['overlap'])==int(score['support']),
            'Inconsistent observation or switch count.')
    f,a,b,n = (int(r[k]) for k in ('failed','outside','inaccurate','valid'))
    require(0<=max(a,b)<=f<=min(a+b,2*n) and n+int(r['interrupted'])==int(r['brackets'])
            and float(r['eq_error'])<=1.e-8,'Inconsistent switch directions.')
    require(0<=int(r['coarse_thin'])<=int(r['coarse_changes'])<=int(r['brackets'])
            and int(r['switches'])<=int(r['coarse_changes']) and float(r['coarse_excess'])>=0,
            'Inconsistent trajectory diagnostics.')


def training(root,case,add):
    info, = read(root,'PA',case,'screen')
    add('screen',case,info)
    live = int(info['live'])
    require(0<=int(info['targets'])<=live<=int(info['total']),'Invalid training screen.')
    for job,name,tags in [('PA','fit',TRAIN),('PB','local',('local','ordered')),
                          ('PH','paths',('penalty','ordered','tie','release'))]:
        items = read(root,job,case,name)
        index = indexed(items,('tag',),[(t,) for t in tags])
        for r in items:
            require(int(r['live'])==live-int(r['removed'])+int(r['added']) and
                    int(r['hidden'])<=int(r['changes']) and int(r['thin'])<=int(r['changes']) and
                    0<=float(r['excess']) and int(r['edges'])<=int(info['all_edges']),
                    'Mismatched training counts.')
            if r['tag'] not in ('free','penalty'):
                require(int(r['added'])==0,'An inactive training collision entered.')
            add(name,case,r)
        if name=='local':
            reference = index['ordered',]
        if name=='paths':
            same(reference,index['ordered',],('retained','added','removed','live','changes','thin'))
            for t in ('ordered','tie','release'):
                require(index[t,]['inactive']=='0','Training witness constraint failed.')
            n = int(info['inactive'])
            require(int(index['ordered',]['contact'])==0 and
                    n==int(index['release',]['walls'])<=int(index['tie',]['walls'])
                    <=int(index['ordered',]['walls'])==n+int(info['contacts']),
                    'Unexpected training constraint set.')
    bound = read(root,'PK',case,'ceiling')
    tags = ('box','release','tie','ordered')
    ceilings = indexed(bound,('tag',),[(t,) for t in tags])
    for t in tags:
        r = ceilings[t,]
        actual = index['penalty' if t=='box' else t,]
        require(int(r['live'])==live and r['removed']==actual['removed']
                and 0<=int(r['blocked'])<=int(r['no_handoff'])<=live
                and int(r['removed'])<=live-int(r['blocked'])
                and int(r['handoff'])<=min(int(r['removed']),live-int(r['no_handoff'])),
                'Actual gate exceeds the upper bound.')
        add('ceiling',case,r)
    for key in ('blocked','no_handoff','choices'):
        numbers = [int(ceilings[t,][key]) for t in tags]
        require(numbers==sorted(numbers,reverse=key=='choices'),'Constraints are not nested.')
    for job,name in [('PA','align'),('PB','adjust'),('PH','refit')]:
        r, = read(root,job,case,name)
        if name!='align':
            require(int(r['live'])==live-int(r['removed'])+int(r['added']),'Invalid refit totals.')
        add(name,case,r)


def collect(root,dest):
    records = {}
    def add(name,case,r):
        records.setdefault(name,[]).append(dict(case=case,**r))
    def controls(key):
        return {(r['case'],r.get('split',r.get('seed'))):r
                for r in rows(HERE/'results'/f'reserve_{key}.csv') if r['tag']=='normal'}
    prior = {k:controls(k) for k in ('roots','contact','scores','samples','floor')}
    for case,K in CASES.items():
        training(root,case,add)
        parts = KS if case.startswith('k') else LORENZ+FRESH
        for i,(tags,jobs) in enumerate(((FIRST,'CDEFG'),(SECOND,'IJLMN'))):
            checks,contact,fresh,early,late = ['P'+q for q in jobs]
            grid = [(s,t) for s in parts for t in tags]
            roots = indexed(read(root,checks,case,'roots'),('split','tag'),grid)
            scores = indexed(read(root,checks,case,'scores'),('split','tag'),grid)
            details = read(root,contact,case,'contact')
            if not case.startswith('k'):
                details.extend(read(root,fresh,case,'contact'))
            switches = indexed(details,('split','tag'),grid)
            for s,t in grid:
                r,v,w = roots[s,t],scores[s,t],switches[s,t]
                consistency(r,roots[s,'normal'])
                edge(w,v,K)
                require(int(v['support'])-int(scores[s,'normal']['support'])==
                        int(v['gained_overlap'])-int(v['lost_overlap']),'Changed counts of membership.')
                if t=='normal':
                    ref = prior['roots'][case,s]
                    require(r['active']==ref['inside'] and r['owned']==ref['owned']
                            and r['total']==prior['floor'][case,s]['roots'],'Changed reference intersections.')
                    same(v,prior['scores'][case,s],('hard','soft','secants','support','overlap','switches'))
                    same(w,prior['contact'][case,s],('brackets','hidden','valid','failed','outside','inaccurate'))
                    if i:
                        continue
                for name,item in [('roots',r),('scores',v),('contact',w)]:
                    add(name,case,item)
            for seed in range(9501,9505):
                data = read(root,early if seed<9503 else late,case,str(seed))
                index = indexed(data,('tag',),[(t,) for t in tags if t not in ('free','trace','penalty')])
                same(index['normal',],prior['samples'][case,str(seed)],('soft_w1','hard_w1'))
                for r in data:
                    require(int(r['K'])==K and int(r['seed'])==seed and
                            all(math.isfinite(float(r[k])) and float(r[k])>=0 for k in ('soft_w1','hard_w1')),
                            'Invalid sample comparison.')
                    if not (i and r['tag']=='normal'):
                        add('samples',case,r)
    dest.mkdir(exist_ok=True,parents=True)
    for name,items in records.items():
        table(dest/f'ribbon_{name}.csv',items)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
