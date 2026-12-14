"""Join paired controls, receiver availability and actual transfers, without using weights."""
import argparse
from collections import defaultdict
from itertools import product
import math
from pathlib import Path

from arc_report import grid,paired,verify_scores
from receiver_archive_report import BUDGETS,CASES
from report import HERE,rows,table


TAGS = ('base','inverse','wide','fixed','target','control','frame','old','union','signed','teach','safe')
SEEDS = ('9501','9502','9503','9504')
SAME_GATE = dict(inverse='base',fixed='wide',old='target',union='target')
SAME_MAP = dict(wide='base',fixed='inverse',target='inverse',signed='base',teach='inverse',safe='union')
BOUNDS = [f'{key}_{b}' for key in ('locked','unfit') for b in (2,4,8,16)]
FIELDS = ('n top inside owned removed added top_added top_removed both inaccurate '
          'live_never never learned lost resolved').split()+BOUNDS


def root_counts(data,sites):
    """A row is omitted by the audit only if both the old and new domains are empty."""
    idx = {(r['split'],r['expert'],r['tag']):r for r in data}
    if len(idx)!=len(data):
        raise ValueError('Repeated root counts.')
    zero = dict.fromkeys(FIELDS,0)
    totals = {(s,t):zero.copy() for s,_ in sites for t in TAGS}
    for (s,k),ref in sites.items():
        initial = idx.get((s,k,'base'),{})
        if int(ref.get('inside',0)) and not initial:
            raise ValueError('Missing original chart.')
        compare = dict.fromkeys(TAGS,zero)
        for t in TAGS:
            row = idx.pop((s,k,t),{})
            if not row and not int(initial.get('n',0)):
                continue
            if not row or row['sites']!=ref['roots'] or not int(ref['roots']):
                raise ValueError('Incomplete intersection audit.')
            r = {f:int(row[f]) for f in FIELDS}
            compare[t] = r
            n,m,top = r['n'],r['inside'],r['top']
            before = int(initial.get('never',0))
            if not (min(r.values())>=0 and n==int(initial.get('n',0))
                    and top==int(initial.get('top',0))<=n
                    and m==n-r['removed']+r['added'] and n+r['added']<=int(ref['roots'])
                    and r['owned']==top-r['top_removed']+r['top_added']<=m
                    and r['top_removed']<=top and r['inaccurate']<=m and r['live_never']<=m
                    and r['never']-r['removed']<=r['live_never']<=r['never']+r['added']
                    and r['never']==before-r['learned']+r['lost']<=n
                    and r['learned']<=before and r['lost']<=n-before
                    and r['resolved']<=min(r['learned'],r['both'])
                    and r['both']-r['resolved']<=n-before-r['lost']
                    and r['both']<=r['removed']<=n-r['locked_8']
                    and r['both']<=n-r['unfit_8'] and r['never']<=r['unfit_16']
                    and all(r[f'{key}_{b}']>=r[f'{key}_{2*b}'] for key in ('locked','unfit')
                            for b in (2,4,8))
                    and all(r[f'locked_{b}']<=r[f'unfit_{b}']<=n for b in (2,4,8,16))):
                raise ValueError(f'Inconsistent intersection counts for {s}, {k}, {t}.')
            if t=='base' and any(r[f] for f in ('learned','lost','added','removed','top_added','top_removed')):
                raise ValueError('The reference changed its own domains or inverse maps.')
            if 'inside' in ref and (int(ref['inside']),int(ref['owned']))!=(n,top):
                raise ValueError('Reference domain changed.')
            for f,x in r.items():
                totals[s,t][f] += x
        for t,a in compare.items():
            if any(a[f]!=compare['base'][f] for f in BOUNDS[:4]):
                raise ValueError('Changed reference score bound.')
            for source,keys in [(SAME_GATE,'inside owned removed added top_removed top_added'.split()),
                                (SAME_MAP,['never','learned','lost']+BOUNDS[4:])]:
                if t in source and any(a[f]!=compare[source[t]][f] for f in keys):
                    raise ValueError(f'Unpaired intervention in {s}, {k}, {t}.')
    if idx:
        raise ValueError('Unrecognized intersection key.')
    for (s,t),a in totals.items():
        yield dict(split=s,tag=t,**a)


def components(data,score,K):
    index = {(r['split'],r['tag']):r for r in score}
    group = list(product(index,('owner','support'),('8','24')))
    keys = [(s,t,a,b,str(k)) for (s,t),a,b in group for k in range(K)]
    by_key = grid(data,'split tag role degree expert',keys)
    for (s,t),role,degree in group:
        sub = [by_key[s,t,role,degree,str(k)] for k in range(K)]
        totals = {f:sum(int(r[f]) for r in sub) for f in ('points','pieces','outside')}
        totals['pairs'] = sum(math.comb(int(r['points']),2) for r in sub)
        if totals['points']!=int(index[s,t]['points' if role=='owner' else 'support']):
            raise ValueError('Mismatched support size.')
        if role=='support' and int(index[s,t]['secants'])>totals['pairs']:
            raise ValueError('More failed secants than available frame pairs.')
        if any(not 0<=int(r['outside'])<=int(r['points']) or
               not int(int(r['points'])>0)<=int(r['pieces'])<=int(r['points']) for r in sub):
            raise ValueError('Invalid component counts.')
        yield dict(split=s,tag=t,role=role,degree=degree,**totals)


def collect(root,dest):
    tables = defaultdict(list)
    for case,K in CASES.items():
        def get(job,key):
            return rows(root/('study'+job)/case/(key+'.csv'))
        def add(name,data):
            tables[name].extend(dict(case=case,**r) for r in data)
        splits = ('standard','bursts') if case.startswith('ks') else ('20270627','20270704')
        experts = [str(k) for k in range(K)]
        sites = grid(get('HF','search')+get('HH','sites'),'split expert',
                     product(('train',*splits),experts))
        raw = paired(get('HN','roots'),get('HS','roots'))+paired(get('HM','roots'),get('HR','roots'))
        counts = list(root_counts(raw,sites))
        add('roots',counts)
        train = {r['tag']:r for r in counts if r['split']=='train'}
        score = paired(get('HK','scores'),get('HQ','scores'))
        verify_scores(score,splits,TAGS,K)
        add('scores',score)
        graph = paired(get('HM','components'),get('HR','components'))
        add('components',components(graph,score,K))
        projected = ('old','union')
        protect = grid(get('HO','protect'),'tag expert',product(projected,experts))
        fit = {r['expert']:r for r in get('HI','fit') if r['tag']=='target'}
        for (t,k),r in protect.items():
            if not (r['incoming']==fit[k]['points'] and 0<=float(r['alpha'])<=1
                    and int(r['added'])==int(r['lost'])==0
                    and 0<=int(r['raw_lost'])<=int(r['valid'])<=int(r['n'])
                    and 0<=int(r['raw_added'])<=int(r['valid_edges'])<=int(r['edges'])):
                raise ValueError('Training support protection failed.')
        add('protect',protect.values())
        coverage = grid(get('HO','coverage'),'tag budget',product(projected,map(str,BUDGETS)))
        for (t,b),r in coverage.items():
            if not (0<=int(r['targets'])<=int(r['affordable'])<=int(r['edge'])
                    <=int(r['point'])==train[t]['n']-train[t]['never']):
                raise ValueError('Training coverage mismatch.')
        add('protected_coverage',coverage.values())
        offers = grid(get('HP','offers'),'tag',[(t,) for t in ('signed','teach','safe')])
        for (t,),r in offers.items():
            if not (0<=int(r['recovered'])<=train[t]['learned'] and
                    int(r['recovered'])<=int(r['targets'])<=train[t]['n']-train[t]['unfit_8']):
                raise ValueError('Inconsistent candidate labels.')
        add('offers',offers.values())
        for seed in SEEDS:
            gen = paired(get('HL',seed),get('HT',seed))
            grid(gen,'tag',[(t,) for t in TAGS if t!='fixed'])
            if any(r['seed']!=seed or int(r['K'])!=K or not 0<=float(r[q])<math.inf
                   for r in gen for q in ('soft_w1','hard_w1')):
                raise ValueError('Invalid sample diagnostics.')
            add('samples',gen)
    dest.mkdir(exist_ok=True,parents=True)
    for name,records in tables.items():
        table(dest/f'receiver_{name}.csv',records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
