"""Audit matched requests, coverage changes and decoder-only comparisons."""
import argparse
import math
from collections import defaultdict
from pathlib import Path

from corridor_report import CASES,check_counts,check_eval
from rank_report import LATE
from report import HERE,NAMES,rows,table
from segment_report import KS,LORENZ,FRESH,indexed,read,require,same


MODES = ('start','matched','consistent','raw','unordered','random')
GATES = ('start','consistent','unordered')
SUBSETS = ('high','random')
SOLUTIONS = ('original','free','matched','consistent')
ARMS = tuple(t+'_'+key for t in GATES for key in ('fit','repair'))


def claims(root,c,append):
    plans = read(root,'TA',c,'plans')
    v = indexed(plans,('subset','tag'),[(a,b) for a in SUBSETS for b in SOLUTIONS])
    for r in plans:
        sub,tag = r['subset'],r['tag']
        same(r,v[sub,'original'],('total','feasible','can_offset'))
        n,ready,affected,upper = [int(r[k]) for k in ('n','ready','affected','upper')]
        require(0<=ready<=n<=int(r['total']) and 0<=affected<=n and
                0<=upper<=n and 0<=int(r['contrast'])<=int(r['ordered'])<=n,'Invalid plan.')
        if tag=='original':
            same(r,dict(n=r['total'],changed=0,flips=0),('n','changed','flips'))
        else:
            require(ready==n<=int(r['feasible']),'Ineligible receiver.')
        if tag=='consistent':
            same(r,v[sub,'matched'],('n','ready'))
            require(not affected and upper==n,'Inconsistent shared endpoint.')
        append('plans',c,r)
    data = read(root,'TB',c,'settings')
    params = indexed(data,('tag',),[(t,) for t in MODES])
    for r in data:
        same(r,params['start',],('initial',))
        if r['tag']!='raw':
            same(r,dict(final=r['initial']),('final',))
        require(float(r['factor'])>0,'Nonpositive gate scale.')
        append('settings',c,r)
    same(params['raw',],params['unordered',],('unscaled',))
    scores = read(root,'TB',c,'scores')
    ix = indexed(scores,('tag','subset','parts'),[(m,s,p) for m in MODES
                 for s in SUBSETS for p in ('2','8')])
    for r in scores:
        t,s,p = r['tag'],r['subset'],r['parts']
        n,cov,top,both,apart,passed = [int(r[k]) for k in
                ('n','covered','different','still_shared','apart','passed')]
        require(n==int(v[s,'original']['total']) and apart+both==top and
                0<=passed<=min(apart,cov)<=max(apart,cov)<=n and 0<=apart<=top<=n,
                'Inconsistent pair counts.')
        require(all(int(r[k])<=int(ix[t,s,'2'][k]) for k in
                    ('covered','different','apart','passed')),'Non-nested probe.')
        if t=='raw':
            same(r,ix['unordered',s,p],('different',))
        if t=='start':
            require(not top,'Initially different winners.')
        append('pairs',c,r)
    scale = read(root,'TI',c,'scale')
    g = indexed(scale,('tag','subset'),[(m,s) for m in MODES for s in (*SUBSETS,'roots')])
    for r in scale:
        t,s = r['tag'],r['subset']
        same(r,g['start',s],('hit','found','distance','n','unique'))
        require(0<=int(r['apart'])<=int(r['enough'])<=int(r['possible'])<=int(r['n']) and
                0<=float(r['variation'])<=float(r['bound'])+1.e-8 and
                int(r['hit'])<=int(r['n']) and int(r['found'])<=int(g['start','roots']['n']),
                'Invalid query or contrast bound.')
        if s!='roots':
            same(r,ix[t,s,'8'],('n','apart'))
        append('scale',c,r)
    ties = read(root,'TK',c,'ties')
    indexed(ties,('tag',),[(m,) for m in GATES])
    for r in ties:
        require(0<int(r['valid'])==int(r['brackets'])-int(r['interrupted']),'Invalid training ties.')
        append('ties',c,r)


def members(r,start):
    a = {k[7:]:int(v) for k,v in r.items() if k.startswith('member_')}
    require(min(a.values())>=0 and
            a['raw_after']==a['raw_before']-a['raw_lost']+a['raw_gained']==int(r['support']) and
            a['good_before']==a['kept']+a['ejected']+a['degraded'] and
            a['good_after']==a['kept']+a['gained']==int(r['support'])-int(r['bad_member']) and
            a['covered_after']==a['covered_before']-a['lost_frames']+a['gained_frames']
            ==int(r['n'])-int(r['uncovered']),'Invalid membership accounting.')
    same(r,start,('K','d','n','member_raw_before','member_good_before','member_covered_before'))
    same(a,r,('K','n'))


def held(root,c,K,append,prior):
    sets = [KS] if c=='ks' else [LORENZ,FRESH,LATE[:2],LATE[2:]]
    for splits,first,second,common in zip(sets,('TC','TD','TE','TF'),('TM','TN','TP','TR'),
                                          ('TO','TT','TV','TX')):
        data = read(root,first,c,'swap')
        a = indexed(data,('tag','split'),[(m,s) for m in MODES for s in splits])
        pool = read(root,common,c,'common')
        shared = indexed(pool,('tag','split'),list(a))
        for (m,s),r in shared.items():
            n,total,lost,usable,apart,gained = [int(r[k]) for k in
                     ('before','after','lost','usable','apart','gained')]
            same(r,shared['start',s],('pool','before'))
            require(n==int(shared['start',s]['after']) and n-lost+gained==total and
                    0<=apart<=usable<=lost<=n and 0<=gained<=total<=int(r['pool']),
                    'Unpaired shared search.')
            append('common',c,dict(**r,independent=a[m,s]['after']))
        for r in data:
            t,s = r['tag'],r['split']
            start = a['start',s]
            check_counts(r,K)
            check_eval(r,K)
            members(r,start)
            n,lost,usable,apart,gained = [int(r[k]) for k in ('before','lost','usable','apart','gained')]
            require(n==int(start['after']) and 0<=apart<=usable<=lost<=n and
                    0<=gained<=int(r['after'])==int(r.get('continuous',r['active'])) and
                    n-lost+gained+int(r['residual'])==int(r['after']),'Invalid root accounting.')
            require(int(r['member_degraded'])==0,'Frozen decoder changed.')
            if t=='start':
                prev = prior[c,s]
                same(r,prev,[k for k in prev if k in r and prev[k]!=''])
                require(not (lost or gained),'Unstable reference roots.')
            if t=='raw':
                same(r,a['unordered',s],('valid','switches','hard','bad_top','gap_p95'))
            append('held',c,r)
        rows2 = read(root,second,c,'readout')
        indexed(rows2,('tag','split'),[(m,s) for m in GATES+ARMS for s in splits])
        for r in rows2:
            t,s = r['tag'],r['split']
            ref = a[t.split('_')[0],s]
            check_eval(r,K)
            members(r,a['start',s])
            same(r,ref,('K','n','switches','brackets','valid','interrupted','support','overlap',
                        'member_raw_lost','member_raw_gained'))
            if t in GATES:
                same(r,ref,list(r))
            append('readout',c,dict(roots=shared[t.split('_')[0],s]['after'],**r))


def surfaces(root,append):
    for name in NAMES:
        for seed in ('1','4','5'):
            f = root/'studyTY'/seed/name
            data = rows(f/'metrics.csv')
            its = indexed(data,('tag',),[(m,) for m in ('start','fit','repair')])
            stats = indexed(rows(f/'strength.csv'),('tag',),[('fit',),('repair',)])
            same(stats['fit',],stats['repair',],('brackets','edges','valid','interrupted'))
            for r in data:
                same(r,its['start',],('K','n','d','support','overlap','sigma_min','sigma_max',
                                       'test_pairs','ordered_pairs','ordered_triples'))
                require(r['name']==name and r['seed']==seed and int(r['n'])==4096 and
                        int(r['d'])==(1 if name=='circle' else 2) and
                        int(r['support'])==int(r['sites']) and
                        0<=int(r['outside'])<=int(r['ordered_pairs']),'Unmatched surface.')
                require(float(r['jvp_check'])<1.e-8 and
                        max(float(r[k]) for k in ('noisy_check','soft_check'))<1.e-5,
                        'Surface mixture mismatch.')
                extra = stats['fit',]
                append('surface',name,dict(**r,edges=extra['edges'],ties=extra['valid']))


def collect(root,dest):
    result = defaultdict(list)
    def append(name,case,r):
        for k,value in r.items():
            if k not in ('tag','name','subset','split') and not (
                    k in ('triple_c1_max','triple_c1_p95') and not int(r['ordered_triples'])):
                require(math.isfinite(float(value)),f'Invalid {name} {k}.')
        result[name].append(dict(case=case,**r))
    prior = {(r['case'],r['split']):r for r in rows(HERE/'results/rank_swap.csv') if r['tag']=='start'}
    gen = {(r['case'],r['seed']):r for r in rows(HERE/'results/rank_samples.csv') if r['tag']=='start'}
    for c,K in CASES.items():
        claims(root,c,append)
        held(root,c,K,append,prior)
        for seed,job in enumerate(('TQ','TS','TU','TW'),9501):
            samples = read(root,'TG' if seed<9503 else 'TH',c,str(seed))+read(root,job,c,str(seed))
            q = indexed(samples,('seed','tag'),[(str(seed),m) for m in MODES+ARMS])
            same(q[str(seed),'start'],gen[c,str(seed)],('soft_w1','hard_w1'))
            for r in samples:
                require(int(r['K'])==K and r['name']==('ks' if c=='ks' else 'lorenz') and
                        min(float(r[k]) for k in ('soft_w1','hard_w1'))>=0.,'Invalid generation.')
                append('samples',c,r)
    surfaces(root,append)
    dest.mkdir(exist_ok=True,parents=True)
    for name,data in result.items():
        table(dest/f'pact_{name}.csv',data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
