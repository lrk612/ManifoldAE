"""Pair full-chart replay audits. Points and secants count once per containing chart."""
import argparse
from itertools import product
import math
from pathlib import Path

from arc_report import CASES,grid
from report import HERE,rows,table


OLD = ('base','inner','guided')
NEW = ('base','budget','ray','project')
KS = ('standard','bursts','val_bursts')
LORENZ = ('20270711','20270718','20270725','20270801')
COUNTS = ('points','point_before','point_after','point_lost','point_rescued',
          'pairs','before','after','lost','rescued')
METRICS = ('rms','maximum','drift')
TOL = 1.e-11


def check(r,ref):
    where = (r['split'],r['expert'],r['tag'])
    if any(r[f]!=ref[f] for f in ('points','pairs','point_before','before')):
        raise ValueError(f'Changed support or original failures at {where}.')
    for name,prefix in [('points','point_'),('pairs','')]:
        old,new,lost,saved = [r[prefix+f] for f in ('before','after','lost','rescued')]
        if not (0<=saved<=old<=r[name]-lost and lost>=0 and new==old+lost-saved):
            raise ValueError(f'Invalid {name} accounting at {where}.')
    n = r['points']
    rms,maximum,d = (r[f] for f in METRICS)
    if not (0<=r['pairs']<=n*(n-1)//2 and all(0<=r[f]<math.inf for f in METRICS)
            and (n or rms==maximum==d==0.) and rms-TOL<=maximum<=rms*math.sqrt(n)+TOL
            and abs(rms-ref['rms'])-TOL<=d<=rms+ref['rms']+TOL
            and (maximum>.05)==bool(r['point_after'])):
        raise ValueError(f'Invalid chart metrics at {where}.')
    if r['tag']=='base' and any(r[f] for f in ('lost','rescued','point_lost','point_rescued','drift')):
        raise ValueError(f'Changed reference at {where}.')
    if r['split']=='train' and r['tag'] in ('ray','project') and (
            r['point_lost'] or r['lost'] or rms>ref['rms']+TOL):
        raise ValueError(f'Violated a training constraint at {where}.')


def paired(first,second,splits,K):
    experts = list(map(str,range(K)))
    index = {}
    for data,tags in ((first,OLD),(second,NEW)):
        block = grid(data,'split expert tag',product(splits,experts,tags))
        for key,row in block.items():
            try:
                r = dict(row,**{f:int(row[f]) for f in COUNTS},**{f:float(row[f]) for f in METRICS})
            except (KeyError,TypeError,ValueError) as exc:
                raise ValueError(f'Invalid audit row at {key}.') from exc
            if key in index and r!=index[key]:
                raise ValueError(f'Unpaired reference at {key}.')
            index[key] = r
    for split,tag in product(splits,(*OLD,*NEW[1:])):
        group = [index[split,k,tag] for k in experts]
        worse = 0
        for r in group:
            ref = index[split,r['expert'],'base']
            check(r,ref)
            worse += r['rms']>ref['rms']+TOL
        totals = {f:sum(r[f] for r in group) for f in COUNTS}
        if not totals['points']:
            raise ValueError(f'No covered points on {split}.')
        # Pool squared per-point errors, including domains with very different sizes.
        def pooled(field):
            return math.sqrt(math.fsum(r['points']*r[field]**2 for r in group)/totals['points'])
        yield dict(split=split,tag=tag,**totals,rms=pooled('rms'),maximum=max(r['maximum'] for r in group),
                   drift=pooled('drift'),worse=worse,active=sum(r['points']>0 for r in group))


def summary(root):
    result = []
    for case,K in CASES.items():
        tests = KS if case.startswith('ks') else LORENZ
        for left,right,splits in (('JA','JD',('train',)),('JB','JE',tests)):
            a,b = (rows(root/('study'+job)/case/'audit.csv') for job in (left,right))
            result.extend(dict(case=case,**r) for r in paired(a,b,splits,K))
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    result = summary(cfg.root)
    cfg.dest.mkdir(parents=True,exist_ok=True)
    table(cfg.dest/'trust_summary.csv',result)
