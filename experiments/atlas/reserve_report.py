"""Audit the gap between two-sided inverse feasibility and actual routing."""
import argparse
import math
from pathlib import Path

from report import HERE,rows,table
from segment_report import CASES,FRESH,KS,LORENZ,counts,indexed,read,require,same
from weld_report import change,soft


FIXED = ('base','normal','frame','pair','safe')
ROUTED = ('base','normal','pair','control','point','arc','smooth')
ROUTE = ('control','point','arc')
INVERSE = dict(base='base',normal='base',frame='frame',pair='pair',safe='safe',
               control='base',point='pair',arc='pair',smooth='pair')


def capacity(row,reference):
    require(row['roots']==reference['roots'] and
            int(row['bad'])==int(row['uncovered'])+int(row['forced']),'Crossing set changed.')
    change(reference['bad'],row['bad'],row['lost'],row['rescued'],row['roots'])
    a,b,p = (float(row[key]) for key in ('point_max','pair_max','pair_p95'))
    require(0<=a<=b and 0<=p<=b and math.isfinite(b) and (b>.05)==bool(int(row['bad'])),
            'Invalid error lower bound.')


def switches(r,t,K):
    soft(r)
    require((r['tag'],r['split'])==(t['tag'],t['split']) and int(r['K'])==K and r['d']=='2'
            and r['switches']==t['switches'] and int(r['tie'])==2*(int(r['switches'])-int(r['interrupted']))
            and int(t['brackets'])==int(t['valid'])+int(t['interrupted']) and float(t['eq_error'])<=1.e-8,
            'Switch populations disagree.')
    n,f = 2*int(t['valid']),int(t['failed'])
    a,b = int(t['inaccurate']),int(t['outside'])
    require(0<=max(a,b)<=f<=min(n,a+b),'Impossible count of failed directions.')


def training(root,case,K,prior,save):
    previous = [r for r in rows(HERE/'results/patch_plan_split.csv') if r['case']==case]
    current = read(root,'OL',case,'split')
    keys = [(t,str(n)) for t in ('bounded','unbounded') for n in (1,4,16,0)]
    old = indexed(previous,('tag','parts'),keys)
    new = indexed(current,('tag','parts'),keys)
    for key,r in new.items():
        n = int(r['parents'])
        require(r['parents']==old[key]['parents'] and r['optimal']==old[key]['optimal']=='1' and
                int(r['upper'])==int(r['covered'])==n-int(r['dropped']) and
                0<=int(r['forced'])<=int(r['dropped'])<=n,'Invalid grouped coverage.')
        save('split',case,dict(previous=old[key]['dropped'],**r))
    for tag in ('bounded','unbounded'):
        drop = [int(new[tag,str(j)]['dropped']) for j in (1,4,16,0)]
        require(drop==sorted(drop,reverse=True),'Inconsistent subdivision.')
    for j in ('1','4','16','0'):
        require(int(new['bounded',j]['dropped'])>=int(new['unbounded',j]['dropped']),
                'Unbounded coverage cannot decrease.')
    data = read(root,'OA',case,'floor')
    floors = indexed(data,('tag',),[(t,) for t in FIXED])
    for r in data:
        capacity(r,prior)
        save('floor',case,dict(split='train',**r))
    require(floors['safe',]['lost']=='0','Witness protection failed.')
    it = read(root,'OA',case,'iterations')
    seq = indexed(it,('iteration',),[(str(i),) for i in range(13)])
    for i,tag in [('0','base'),('12','pair')]:
        same(seq[i,],floors[tag,],('bad','uncovered','lost'))
        same(seq[i,],dict(worst=floors[tag,]['pair_max']),('worst',))
    for r in it:
        save('iterations',case,r)
    changes = read(root,'OA',case,'changes')
    indexed(changes,('expert',),[(str(k),) for k in range(K)])
    for r in changes:
        require(0<=float(r['factor'])<=1 and 0<=float(r['shift']) and
                0<=int(r['centers'])<=128,'Invalid decoder correction.')
        save('changes',case,r)
    routes = read(root,'OE',case,'route')
    idx = indexed(routes,('tag',),[(t,) for t in ROUTE])
    for r in routes:
        require(0<=int(r['met'])<=int(r['eligible'])<=int(r['active']) and
                int(r['switched'])<=int(r['eligible']) and int(r['added'])<=int(r['inside'])
                and r['active']==idx['control',]['active'] and
                r['mode']==('point' if r['tag']=='point' else 'arc'),'Invalid arc selection.')
        save('route',case,r)
    rec, = read(root,'OE',case,'calibration')
    save('calibration',case,rec)


def collect(root,dest):
    prior = {(r['case'],r['split']):r for r in rows(HERE/'results/patch_plan_floor.csv')
             if r['tag']=='base'}
    reference = {(r['case'],r['split']):r for r in rows(HERE/'results/segment_roots.csv')
                 if r['tag']=='base'}
    samples = {(r['case'],r['seed']):r for r in rows(HERE/'results/segment_samples.csv')
               if r['tag']=='base'}
    records = {}
    def add(name,case,data):
        records.setdefault(name,[]).append(dict(case=case,**data))
    for case,K in CASES.items():
        training(root,case,K,prior[case,'train'],add)
        splits = KS if case.startswith('k') else LORENZ+FRESH
        seen,capacities = {},{}
        for tags,jobs in ((FIXED,('OB','OC','OD')),(ROUTED,('OF','OG','OH'))):
            grid = [(s,t) for s in splits for t in tags]
            floors = indexed(read(root,jobs[0],case,'floor'),('split','tag'),grid)
            roots = read(root,jobs[0],case,'roots')
            require(all((r['split'],r['tag']) in grid and 0<=int(r['expert'])<K for r in roots)
                    and len({(r['split'],r['tag'],r['expert']) for r in roots})==len(roots),
                    'Unknown or duplicate root record.')
            contacts = indexed(read(root,jobs[1],case,'contact'),('split','tag'),grid)
            scores = indexed(read(root,jobs[2],case,'scores'),('split','tag'),grid)
            for s,tag in grid:
                a,b = scores[s,tag],contacts[s,tag]
                switches(a,b,K)
                f = floors[s,tag]
                capacity(f,prior[case,s])
                ident = (s,INVERSE[tag])
                if ident in capacities:
                    same(f,capacities[ident],set(f)-{'tag'})
                else:
                    capacities[ident] = f
                sub = [r for r in roots if r['split']==s]
                c = counts(sub,tag)
                same(c,reference[case,s],('n','top'))
                if tag=='base':
                    same(c,reference[case,s],c.keys())
                if tag in ('pair','frame','safe'):
                    same(c,counts(sub,'normal'),('inside','owned','removed','added','top_added','top_removed'))
                vals = dict(floor=f,scores=a,contact=b,roots=dict(split=s,tag=tag,**c))
                key = s,tag
                for name,r in vals.items():
                    if key in seen:
                        same(r,seen[key][name],r.keys())
                    else:
                        add(name,case,r)
                seen[key] = vals
        budget = read(root,'OK',case,'budget')
        index = indexed(budget,('split','tag'),[(s,t) for s in splits for t in ROUTED[1:]])
        for (s,tag),r in index.items():
            initial = seen[s,'normal']['roots']
            final = seen[s,tag]['roots']
            same(r,dict(total=prior[case,s]['roots'],inside=initial['inside']),('total','inside'))
            same(r,index[s,'normal'],('locked',))
            same(r,index[s,'normal' if tag in ('control','normal') else 'pair'],
                 ('impossible','budget'))
            n,b,h,q = [int(r[key]) for key in ('inside','budget','handoff','missed')]
            m,a,d = [int(r[key]) for key in ('kept','added','removed')]
            require(m+d==n and m+a==final['inside'] and
                    0<=max(int(r['impossible']),int(r['locked']))<=b<=n and
                    0<=h<=d and 0<=q<=m and q+h<=n-b,'Inconsistent two-sided transfer.')
            add('budget',case,r)
        for seed in range(9501,9505):
            data = read(root,'OI' if seed<9503 else 'OJ',case,str(seed))
            grid = indexed(data,('tag',),[(t,) for t in ROUTED])
            same(grid['base',],samples[case,str(seed)],('soft_w1','hard_w1'))
            for r in data:
                require(int(r['seed'])==seed and int(r['K'])==K and all(
                    math.isfinite(float(r[key])) and float(r[key])>=0 for key in ('soft_w1','hard_w1')),
                    'Invalid sampling comparison.')
                add('samples',case,r)
    dest.mkdir(exist_ok=True,parents=True)
    for name,data in records.items():
        table(dest/f'reserve_{name}.csv',data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
