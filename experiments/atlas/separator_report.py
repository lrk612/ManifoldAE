"""Verify prospectively scored pairs, method comparisons and held-out coverage."""
import argparse
import math
from pathlib import Path

from corridor_report import CASES,check_counts,check_eval
from report import HERE,rows,table
from segment_report import KS,LORENZ,FRESH,indexed,read,require,same


METRICS = ('distance','middle','fast','relative','response','strength','order')
MODES = ('base','point','secant','order','slope','focus')
EXTRA_MODES = ('wide','rare','protect')
RUNS = [('grow','RB','RD','RE','RF','RG'),('across','RC','RK','RM','RL','RN'),
        ('grow','RV','RX','RY','RZ','RZ')]


def verify_risk(data):
    q = indexed(data,('exclusion','metric'),[(e,m) for e in ('all','halo') for m in METRICS])
    first = q['all','distance']
    for (e,m),r in q.items():
        early,late,pairs,new,pool,eligible,covered,budget,hits,matched = [
            int(r[k]) for k in 'early late later_pairs new pool eligible covered budget hits stratified'.split()]
        same(r,first,['early','late','later_pairs','pool'])
        same(r,q[e,'distance'],['new','eligible','covered','budget'])
        require(0<=early and 0<=covered<=new<=pairs<=late and covered<=eligible<=pool,'Bad population.')
        require(0<=min(hits,matched)<=max(hits,matched)<=min(budget,covered)
                and budget==max(1,eligible//10),'Bad search budget.')
        for key in ('new','eligible','covered'):
            require(int(r[key])<=int(first[key]),'Removing neighbors increased the pool.')
    return first


def verify_scope(data,limit):
    base = []
    for source in ('observed','union'):
        base.append(verify_risk([r for r in data if r['source']==source]))
    a,b = base
    require(len(data)==4*len(METRICS),'Unexpected search source.')
    same(a,b,['new','early','late','later_pairs'])
    same(a,limit,['new'])
    q = [int(limit[k]) for k in ('same','boundary','inseparable','available')]
    require(min(q)>=0 and sum(q)==int(limit['new']),'Pair accounting mismatch.')
    require(int(a['covered'])<=int(b['covered'])<=q[-1] and
            int(a['eligible'])<=int(b['eligible']),'Bad expanded coverage.')


def verify_panel(data,splits,init,pool):
    grid = [(s,init,mode,part) for s in ('train',*splits)
            for mode in ('initial',*MODES) for part in ('random','weak')]
    index = indexed(data,('split','init','mode','subset'),grid)
    for (split,_,mode,part),r in index.items():
        ref = index[split,init,'initial',part]
        same(r,ref,['pool','n'])
        n = int(r['n'])
        require(0<n==min(int(r['pool']),20000)//(10 if part=='weak' else 1),'Changed panel.')
        if split=='train':
            require(r['pool']==pool,'Changed prospective sampling pool.')
        require(0<=int(r['low'])<=n and 0<=int(r['lost'])<=int(r['small'])<=n and
                float(r['deficit'])>=0,'Inconsistent response counts.')


EXTRA = ('20270919','20270926')
ACQUIRE = ('distance','strength','order','closest','lower','matched')


def check_budget(data,reference,splits):
    grid = [(s,e,m,str(d)) for s in splits for e in ('all','halo')
            for m in ACQUIRE for d in (1000,100,10)]
    index = indexed(data,('split','exclusion','metric','denom'),grid)
    for (s,e,m,d),r in index.items():
        first = index[s,e,'distance','10']
        same(r,first,['new','covered','eligible'])
        if (s,e,'distance') in reference:
            other = reference[s,e,'distance']
            same(r,other,['new','covered','eligible'])
            if d=='10' and m in METRICS:
                same(r,reference[s,e,m],['budget','hits'])
        n,new,hits,total = [int(r[k]) for k in ('eligible','new','hits','covered')]
        require(0<=hits<=total<=min(new,n) and hits<=int(r['budget'])==max(1,n//int(d)),
                'Invalid budget counts.')
        require(int(index[s,e,m,'1000']['hits'])<=int(index[s,e,m,'100']['hits'])
                <=int(index[s,e,m,'10']['hits']),'Non-nested budget results.')


def collect(root,dest):
    response,budget,fixed = [],[],[]
    probes,limits,forecast,train,held,samples = [],[],[],[],[],[]
    def reference(key):
        return [r for r in rows(HERE/'results'/f'corridor_{key}.csv') if r['case']==case]

    for case,K in CASES.items():
        splits = KS if case=='ks' else LORENZ+FRESH
        history = {r['tag']:r for r in reference('history')}
        prior = {r['tag']:r for r in reference('train')+reference('refined')}
        targets = {(r['tag'],r['split']):r for r in reference('held')}
        raw = read(root,'RA',case,'risk')
        require(len(raw)==6*len(METRICS),'Unexpected forecast rows.')
        bases = {}
        for label,before,after in [('grow',prior['grow'],prior['grow_none']),
                                   ('across',prior['across'],prior['across_frame']),
                                   ('joint',history['joint'],prior['grow'])]:
            r = verify_risk([p for p in raw if p['tag']==label])
            require(r['early']==before['active'] and r['late']==after['active'],'Divergent re-mining.')
            bases[label] = r
        forecast.extend(dict(case=case,**r) for r in raw)
        known = indexed([r for r in raw if r['tag']=='grow'],('exclusion','metric'),
                        [(e,m) for e in ('all','halo') for m in METRICS])
        for job,tags in [('RH',('train',)),('RI',('bursts',) if case=='ks' else splits)]:
            probe = read(root,job,case,'scope')
            cap = read(root,job,case,'limits')
            indices = indexed(cap,('split',),[(s,) for s in tags])
            require(len(probe)==len(tags)*4*len(METRICS),'Unexpected coverage split.')
            for split in tags:
                verify_scope([r for r in probe if r['split']==split],indices[split,])
            for r in probe:
                if job=='RH' and r['source']=='observed':
                    old = known[r['exclusion'],r['metric']]
                    same(old,r,[k for k in old if k!='tag'])
                if job=='RI':
                    late = targets['grow_none',r['split']]
                    require(r['late']==late['active'],'Changed held roots.')
            probes.extend(dict(case=case,**r) for r in probe)
            limits.extend(dict(case=case,**r) for r in cap)

        reference_scores = {(r['split'],r['exclusion'],r['metric']):r for r in probes
                            if r['case']==case and r['source']=='union' and r['split']!='train'}
        jobs = [('RS',('bursts','val_bursts'))] if case=='ks' else [
            ('RS',LORENZ),('RT',FRESH),('RU',EXTRA)]
        for job,tags in jobs:
            batch = read(root,job,case,'search')
            check_budget(batch,reference_scores,tags)
            budget.extend(dict(case=case,**r) for r in batch)
        for job,init in [('RO','grow'),('RP','across')]:
            batch = read(root,job,case,'response')
            verify_panel(batch,('bursts',) if case=='ks' else splits,init,bases[init]['eligible'])
            for r in batch:
                if init=='grow' and r['split']!='train':
                    require(any(p['case']==case and p['source']=='observed' and
                                p['split']==r['split'] and p['exclusion']=='all' and
                                p['eligible']==r['pool'] for p in probes),'Changed held panel.')
                response.append(dict(case=case,**r))

        for label,job,first,fresh,low,high in RUNS:
            tags = [label+'_'+m for m in (EXTRA_MODES if job=='RV' else MODES)]
            expected = bases[label]['eligible']
            if job=='RV':
                expected = next(r['eligible'] for r in probes if r['case']==case and
                                r['split']=='train' and r['source']=='union' and r['exclusion']=='all')
            fitted = read(root,job,case,'train')
            indexed(fitted,('tag',),[(t,) for t in tags])
            for r in fitted:
                check_counts(r,K)
                same(r,prior[label],['K','n','shared','changes','used'])
                require(int(r['pairs'])==int(expected),'Wrong pair bank.')
                train.append(dict(case=case,**r))
            for s in splits:
                data = read(root,fresh if s in FRESH else first,case,s)
                indexed(data,('split','tag'),[(s,t) for t in tags])
                for r in data:
                    check_counts(r,K)
                    check_eval(r,K)
                    same(r,targets[label+'_none',s],['n','shared','support','overlap','valid',
                                                     'switches','brackets','interrupted','changes'])
                    held.append(dict(case=case,**r))
            for seed in range(9501,9505):
                data = read(root,low if seed<=9502 else high,case,str(seed))
                indexed(data,('tag','seed'),[(t,str(seed)) for t in tags])
                for r in data:
                    require(int(r['K'])==K and r['name']==('ks' if case=='ks' else 'lorenz')
                            and min(float(r['soft_w1']),float(r['hard_w1']))>=0,'Bad generator.')
                    samples.append(dict(case=case,**r))
        if case!='ks':
            model_tags = ['grow_base','grow_wide','grow_rare','grow_protect']
            known = {(r['split'],r['tag']):r for r in held if r['case']==case}
            for job,seeds in [('RGA',LORENZ),('RGB',FRESH),('RGC',('20271201','20271208')),
                              ('RGD',('20271215','20271222'))]:
                trial = read(root,job,case,'fixed')
                lookup = indexed(trial,('split','tag'),[(s,t) for s in seeds for t in model_tags])
                for r in trial:
                    split,tag = r['split'],r['tag']
                    check_eval(r,K)
                    same(r,lookup[split,'grow_base'],['n','support','overlap','valid','interrupted','switches'])
                    require(0<int(r['confirmed'])<=int(r['starts']) and
                            0<=int(r['owned'])<=int(r['confirmed']),'Inconsistent flow root counts.')
                    if (split,tag) in known:
                        ref = known[split,tag]
                        require(r['starts']==ref['active'],'Inconsistent initial crossings.')
                        same(r,ref,['soft','hard','switches','valid','failed','interrupted','uncovered'])
                    fixed.append(dict(case=case,**r))
    for name,data in [('forecast',forecast),('scope',probes),('limits',limits),
                      ('train',train),('held',held),('samples',samples),
                      ('response',response),('budget',budget),('fixed',fixed)]:
        for r in data:
            for key,value in r.items():
                if key not in ('case','split','tag','name','exclusion','source','metric','init','mode','subset'):
                    require(math.isfinite(float(value)),f'Nonfinite {key}.')
        table(dest/f'separator_{name}.csv',data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    collect(p.parse_args().root,HERE/'results')
