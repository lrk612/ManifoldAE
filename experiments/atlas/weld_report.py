"""Validate fixed-domain comparisons and collect both training and held-out audits."""
import argparse
import math
from pathlib import Path

from report import HERE,NAMES,rows,table
from segment_report import CASES,FRESH,KS,LORENZ,indexed,read,require,same


DIRECT = ('fit','position','align','plane')
SMOOTH = ('unit','slope','secant','safe')
SAMPLED = ('base','fit','plane','secant','safe')
PAIR_KEYS = 'n errors new_errors fixed pairs before after lost rescued'.split()


def change(before,after,lost,rescued,total):
    a,b,p,q,n = map(int,(before,after,lost,rescued,total))
    require(0<=q<=a<=n and 0<=p<=n-a and b==a-q+p,'Invalid paired change.')


def soft(record):
    require(all(0<=float(record[k])<1.e-5 for k in ('soft_check','noisy_check')),
            'Soft mixture mismatch.')
    require(all(math.isfinite(float(record[k])) and float(record[k])>=0 for k in ('soft','hard')),
            'Invalid reconstruction error.')


def fits(data,tags,K,d,mesh=False):
    index = indexed(data,('tag','expert'),[(t,str(i)) for t in tags for i in range(K)])
    for (tag,i),r in index.items():
        same(r,index[tags[0],i],('n','before','ties','contacts','centers','d'))
        require(int(r['d'])==d and 0<int(r['centers'])<=96 and int(r['n'])>0 and
                0<=int(r['ties'])<=int(r['contacts']),'Invalid fit configuration.')
        if mesh:
            require(int(r['ties'])==0,'Unexpected trajectory supervision.')
        if tag=='safe':
            require(0<=float(r['step'])<=1 and float(r['after'])<=float(r['before'])+1.e-12,
                    'Unsafe training update.')
        yield dict(r,step=r.get('step',1),risk=r.get('risk',0))


def pair_counts(data,tags,K,training):
    experts = sorted({int(r['expert']) for r in data if r['tag']=='base'})
    require(experts and min(experts)>=0 and max(experts)<K and (not training or len(experts)==K),
            'Invalid coverage.')
    index = indexed(data,('tag','expert'),[(t,str(i)) for t in tags for i in experts])
    for tag in tags:
        group = [index[tag,str(i)] for i in experts]
        for r in group:
            b = index['base',r['expert']]
            same(b,r,('n','pairs','before'))
            require(int(b['after'])==int(b['before']) and int(b['lost'])==int(b['rescued'])==0
                    and int(b['new_errors'])==int(b['fixed'])==0,
                    'Changed baseline.')
            change(b['before'],r['after'],r['lost'],r['rescued'],r['pairs'])
            change(b['errors'],r['errors'],r['new_errors'],r['fixed'],r['n'])
        counts = {k:sum(int(r[k]) for r in group) for k in PAIR_KEYS}
        if tag=='safe' and training:
            require(counts['lost']==counts['new_errors']==0,'Training guard violated.')
        yield dict(tag=tag,**counts)


def previous(key):
    return rows(HERE/'results'/f'segment_{key}.csv')


def collect(root,dest):
    dest.mkdir(parents=True,exist_ok=True)
    tables = {}
    def add(key,case,r,**cols):
        tables.setdefault(key,[]).append(dict(case=case,**cols,**r))
    prior = {k:{(r['case'],r['split']):r for r in previous(k) if r['tag']=='normal'}
             for k in ('scores','contact')}
    samples = {(r['case'],r['seed']):r for r in previous('samples') if r['tag']=='normal'}
    for case,K in CASES.items():
        splits = KS if case.startswith('k') else LORENZ+FRESH
        baseline = {}
        def store(key,r,split):
            if r['tag']=='base':
                ident = (key,split,r.get('part'))
                if ident in baseline:
                    same(r,baseline[ident],r.keys())
                    return
                baseline[ident] = r
            item = {'split':split,**r}
            add(key,case,item)
        for a,b,c,d,methods in [('MA','MB','MC','MD',DIRECT),('MG','MH','MI','MJ',SMOOTH)]:
            tags = ('base',)+methods
            for r in fits(read(root,a,case,'fit'),methods,K,2):
                add('fit',case,r)
            grid = [(s,t) for s in splits for t in tags]
            scores = indexed(read(root,c,case,'scores'),('split','tag'),grid)
            ties = indexed(read(root,b,case,'contact'),('split','tag'),grid)
            land = indexed(read(root,c,case,'landing'),('split','tag','part'),
                           [(s,t,p) for s,t in grid for p in ('tie','shared')])
            data = read(root,c,case,'pairs')
            require({r['split'] for r in data}==set(splits),'Unexpected split.')
            for s in ('train',)+splits:
                train = s=='train'
                records = read(root,d,case,'pairs') if train else [r for r in data if r['split']==s]
                for r in pair_counts(records,tags,K,train):
                    if not train:
                        old = prior['scores'][case,s]
                        require(int(r['before'])==int(old['secants']) and int(r['n'])==int(old['support']),
                                'Mismatched support or secant count.')
                    store('pairs',r,s)
            for s,t in grid:
                score,v = scores[s,t],ties[s,t]
                old = prior['scores'][case,s]
                soft(score)
                same(score,old,('n',))
                if t=='base':
                    same(score,old,('soft','hard'))
                    ref = prior['contact'][case,s]
                    same(v,ref,set(ref)-{'parts','case','tag'})
                store('scores',score,s)
                before = ties[s,'base']
                same(v,before,'switches brackets hidden multi valid eq_error interrupted'.split())
                require(int(v['valid'])+int(v['interrupted'])==int(v['brackets'])
                        and float(v['eq_error'])<=1.e-8,'Inconsistent switch brackets.')
                require(all(math.isfinite(float(v[k])) and float(v[k])>=0
                            for k in v if k.endswith(('_p95','_max','_rms'))),
                        'Invalid contact residual.')
                if t=='base':
                    require(int(v['rescued'])==int(v['lost'])==0,'Mismatched contact reference.')
                change(before['failed'],v['failed'],v['lost'],v['rescued'],2*int(v['valid']))
                store('contact',v,s)
                for part in ('tie','shared'):
                    r = land[s,t,part]
                    ref = land[s,'base',part]
                    require(r['n']==old[part] and ref['all_fail']==old[part+'_fail'],
                            'Mismatched original overlap.')
                    for k in ('target','source','joint','accurate','all'):
                        change(ref[k+'_fail'],r[k+'_fail'],r[k+'_lost'],r[k+'_rescued'],r['n'])
                    store('landing',r,s)
        for seed in range(9501,9505):
            data = read(root,'MN' if seed<9503 else 'MO',case,str(seed))
            idx = indexed(data,('tag',),[(t,) for t in SAMPLED])
            same(idx['base',],samples[case,str(seed)],('soft_w1','hard_w1'))
            for r in data:
                require(int(r['seed'])==seed and int(r['K'])==K,'Invalid generation configuration.')
                require(all(math.isfinite(float(r[k])) and float(r[k])>=0 for k in ('soft_w1','hard_w1')),
                        'Invalid sample distance.')
                add('samples',case,r)
    old_mesh = {(r['name'],r['seed'],r['tag']):r for r in previous('mesh')}
    for name in NAMES:
        for seed in (1,4,5):
            for route,plain,smooth in [('base','ME','MK'),('normal','MF','ML')]:
                ref = old_mesh[name,str(seed),route]
                folder = f'{seed}/{name}'
                for job,methods in [(plain,DIRECT),(smooth,SMOOTH)]:
                    data = read(root,job,folder,'metrics')
                    idx = indexed(data,('tag',),[(t,) for t in ('base',)+methods])
                    base = idx['base',]
                    same(base,ref,set(ref)-{'case','tag'})
                    cfg = read(root,job,folder,'strength')
                    for r in fits(cfg,methods,int(ref['K']),int(ref['d']),mesh=True):
                        add('mesh_fit',name,r,route=route,seed=seed)
                    for r in data:
                        soft(r)
                        same(r,base,'name seed K d support test_pairs n sites ordered_pairs ordered_triples'.split())
                        if r['tag']!='base' or job==plain:
                            add('mesh',name,r,route=route)
    for key,records in tables.items():
        table(dest/f'weld_{key}.csv',records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
