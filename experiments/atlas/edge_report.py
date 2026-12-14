"""Check identical gate/seed controls and summarize fresh searches by trajectory split."""
import argparse
from collections import defaultdict
from itertools import product
import math
from pathlib import Path

from arc_report import grid,paired,verify_scores
from regression_report import CASES
from report import HERE,rows,table


TAGS = ('base','point','reach','span','motion','faith','blend','ambient','fence','inner','guided')
INNER = ('fence','inner','guided')
CONFIRM = ('base','inner','guided','motion')
INITIAL = ('20270627','20270704')
FRESH = ('20270711','20270718')


def roots(data,splits,tags,K,parts):
    idx = grid(data,'split tag expert',product(splits,tags,map(str,range(K))))
    fields = ('n starts hermite verified inside owned half half_new_edge half_still '
              'two two_new_edge two_still pushed separated').split()
    for (s,t,k),r in idx.items():
        ref = idx[s,'base',k]
        a = {f:int(r[f]) for f in fields}
        n,m = a['n'],a['inside']
        if not (int(r['parts'])==parts and float(r['buffer'])==.5 and min(a.values())>=0
                and n==int(ref['inside']) and a['owned']<=m<=a['verified']<=a['hermite']<=a['starts']
                and a['half']<=a['two']<=min(n,m) and a['separated']<=a['pushed']<=n
                and 0<=float(r['gap'])<math.inf):
            raise ValueError(f'Invalid root counts in {s}, {t}, {k}.')
        if t=='base' and (a['pushed'] or a['half_still']!=n or a['two_still']!=n):
            raise ValueError('Reference failed its own matching.')
        for f,tol in [('half',.5),('two',2.)]:
            still,shift = a[f+'_still'],float(r[f+'_shift'])
            bound = tol*(a[f]-still)+1.e-6*still
            if not (0<=shift<=bound+1.e-12 and (t!='base' or shift==0.) and
                    max(a[f+'_new_edge'],a[f+'_still'])<=a[f]):
                raise ValueError('Invalid matching distance or count.')
    for split,tag in product(splits,tags):
        group = [idx[split,tag,str(k)] for k in range(K)]
        out = {f:sum(int(r[f]) for r in group) for f in fields}
        for f in ('half_shift','two_shift','gap'):
            out[f] = sum(float(r[f]) for r in group)
        yield dict(split=split,parts=parts,tag=tag,**out)


def scores(data,splits,tags,K):
    # The KS validation block has the same number and length of complete runs.
    same_size = lambda s: 'bursts' if s=='val_bursts' else s
    for split in splits:
        group = [dict(r,split=same_size(split)) for r in data if r['split']==split]
        verify_scores(group,[same_size(split)],tags,K)
    idx = grid(data,'split tag',product(splits,tags))
    for (s,t),r in idx.items():
        base = idx[s,'base']
        if not (r['fixed']==r['retained']==r['switches'] and
                all(r[f]==base[f] for f in ('support','switches','shared','tie','interrupted'))):
            raise ValueError('Encoder change modified the gate.')
        if t in INNER and any(r[f]!=base[f] for f in ('shared_fail','tie_fail')):
            raise ValueError('Overlap-preserving correction changed a handoff.')
    return data


def trace(data):
    idx = defaultdict(list)
    for r in data:
        if not all(math.isfinite(float(r[f])) for f in ('time','first','last','z1','z2','drift','sine')):
            raise ValueError('Nonfinite trace.')
        idx[r['tag'],r['side']].append(r)
    if set(idx)!=set(product(('base','span'),('0','1'))):
        raise ValueError('Missing curve.')
    for tag,key in [('base','first'),('span','last')]:
        xy = []
        for side in ('0','1'):
            group = idx[tag,side]
            ticks = [float(r['time']) for r in group]
            if len(ticks)!=147 or sorted(ticks)!=ticks or not -1<=min(ticks)<max(ticks)<=2:
                raise ValueError('Invalid trace times.')
            if any(r['expert']!=data[0]['expert'] for r in group):
                raise ValueError('Changed chart.')
            if [r['time'] for r in group]!=[r['time'] for r in idx['base',side]]:
                raise ValueError('Changed sampling locations.')
            point, = [r for r in group if r['time']==r[key]]
            xy.append([float(point[f]) for f in ('z1','z2')])
        if math.dist(*xy)>=1.e-8:
            raise ValueError('Unresolved intersection.')
    if not any(not 0<float(r['last'])<1 for r in data):
        raise ValueError('The example must leave its original time edge.')
    return data


def collect(root,dest):
    tables = defaultdict(list)
    for case,K in CASES.items():
        ks = case.startswith('ks')
        test = ('standard','bursts') if ks else INITIAL
        extra = ('bursts','val_bursts') if ks else FRESH
        def get(job,key):
            return rows(root/('study'+job)/case/(key+'.csv'))
        def merge(jobs,key):
            a,b,c = [get(j,key) for j in jobs]
            return paired(paired(a,b),c)
        def add(name,data):
            tables[name].extend(dict(case=case,**r) for r in data)
        if ks:
            add('trace',trace(get('IV','trace')))
        add('roots',roots(merge(('IE','IH','IP'),'roots'),('train',),TAGS,K,4))
        add('roots',roots(merge(('ID','II','IO'),'roots'),test,TAGS,K,8))
        add('roots',roots(get('IT','roots'),extra,CONFIRM,K,16))
        main = scores(merge(('IB','IG','IN'),'scores'),test,TAGS,K)
        repeat = scores(get('IU','scores'),extra,CONFIRM,K)
        if ks:
            # Eight and sixteen subsegments change root search, never frame predictions.
            grid0 = grid(main,'split tag',product(test,TAGS))
            if any(r!=grid0['bursts',r['tag']] for r in repeat if r['split']=='bursts'):
                raise ValueError('Repeated KS frame metrics changed.')
        metrics = main+[r for r in repeat if r['split']!='bursts']
        add('scores',metrics)
        # Per-site checks additionally include fence on the confirmation splits.
        sizes = {(r['split'],f):int(r[f]) for r in metrics if r['tag']=='base'
                 for f in ('tie','shared') if int(r[f])}
        checks = grid(get('IW','overlap'),'split part',sizes)
        for key,row in checks.items():
            if any(int(row[t])!=sizes[key] for t in ('n',*INNER)):
                raise ValueError('Missing pointwise overlap checks.')
        add('overlap',checks.values())
        for seed in ('9501','9502','9503','9504'):
            samples = merge(('IC','IJ','IR' if int(seed)<9503 else 'IS'),seed)
            grid(samples,'tag',[(t,) for t in TAGS])
            if any(r['seed']!=seed or int(r['K'])!=K or not 0<=float(r[q])<math.inf
                   for r in samples for q in ('soft_w1','hard_w1')):
                raise ValueError('Inconsistent paired generation.')
            add('samples',samples)
    dest.mkdir(exist_ok=True,parents=True)
    for name,records in tables.items():
        table(dest/f'edge_{name}.csv',records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
