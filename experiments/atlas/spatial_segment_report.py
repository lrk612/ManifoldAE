"""Pair the float64 segment enclosures with the directed overlap and grid audit."""
import argparse
from collections import Counter
import math
from pathlib import Path

from regression_report import CASES
from report import HERE,rows,table
from spatial_report import STUDIES,TAGS


FIELDS = dict(segments='split source ordered old missed excluded reachable unknown',
              missed='split source target point excluded bound leaves depth witness remaining')
CLASSES = ('excluded','reachable','unknown')


def read(folder,key):
    for r in rows(folder/(key+'.csv')):
        if r.keys()!=set(FIELDS[key].split()) or None in r.values():
            raise ValueError(f'Invalid {key} schema in {folder}.')
        for k,v in r.items():
            if k=='split':
                continue
            r[k] = float(v) if k in ('bound','witness') else int(v)
            if not math.isfinite(r[k]) or k!='witness' and r[k]<0:
                raise ValueError(f'Invalid {k} in {folder}/{key}.')
        yield r


def classify(r):
    depth,leaves,left = r['depth'],r['leaves'],r['remaining']
    w,b = r['witness'],r['bound']
    if depth>15 or r['excluded'] not in (0,1):
        raise ValueError('Invalid search depth or exclusion flag.')
    if w!=-1.:
        # A witness stops the whole search at a dyadic midpoint off the 17-point grid.
        if (not 0<w<1 or (w*2**(depth+1))%2!=1 or (16*w).is_integer()
                or r['excluded'] or b or left or leaves>=2**depth):
            raise ValueError('Invalid interior witness.')
        return 'reachable'
    # A complete binary subdivision of maximum depth h has h+1 to 2**h leaves.
    if not depth+1<=leaves+left<=2**depth:
        raise ValueError('Inconsistent subdivision leaf count.')
    if left:
        if depth!=15 or r['excluded'] or b:
            raise ValueError('Invalid unresolved segment.')
        return 'unknown'
    if not r['excluded'] or b<=1.e-9:
        raise ValueError('Missing positive lower bound on an excluded segment.')
    return 'excluded'


def collect(root,dest,reference=HERE/'results'):
    controls = rows(reference/'spatial_overlap.csv')
    refs = {(r['case'],r['split'],r['tag']):r for r in controls}
    if len(refs)!=len(controls):
        raise ValueError('Duplicate overlap reference.')
    summary,details = [],[]
    for case,K in CASES.items():
        name = 'ks' if case.startswith('ks') else 'lorenz'
        info = dict(study='CF',case=case,name=name,K=K,d=2)
        splits = STUDIES['BY'][name]
        if name=='ks':
            splits = {**STUDIES['BX'][name],**splits}
        folder = root/'studyCF'/case
        sources = {}
        for r in read(folder,'segments'):
            key = split,i = r['split'],r['source']
            if (key in sources or split not in splits or i>=K or not r['ordered']
                    or not r['missed']<=r['old']<=r['ordered']<=splits[split][0]*(K-1)
                    or sum(r[k] for k in CLASSES)!=r['missed']):
                raise ValueError(f'Invalid source summary in {case}/{key}.')
            sources[key] = r
            summary.append(dict(**info,**r))
        for split in splits:
            group = [r for (s,i),r in sources.items() if s==split]
            pairs,old,miss = (sum(r[k] for r in group) for k in ('ordered','old','missed'))
            if not pairs or pairs%2 or any(2*r['ordered']>pairs for r in group):
                raise ValueError(f'Invalid directed support in {case}/{split}.')
            for tag in TAGS:
                ref = refs.pop((case,split,tag),None)
                if (not ref or ref['study']!='CC' or ref['name']!=name or int(ref['K'])!=K
                        or int(ref['d'])!=2 or pairs!=int(ref['ordered_pairs'])
                        or miss!=int(ref['missed_grid']) or tag=='base' and old!=int(ref['outside'])):
                    raise ValueError(f'Changed overlap comparison in {case}/{split}/{tag}.')

        counts,incoming,seen = Counter(),Counter(),set()
        for r in read(folder,'missed'):
            split,i,j,p = (r[k] for k in ('split','source','target','point'))
            key = (split,i,j,p)
            if (key in seen or i==j or (split,i) not in sources or (split,j) not in sources
                    or p>=splits[split][0]):
                raise ValueError(f'Invalid directed observation in {case}/{key}.')
            seen.add(key)
            counts[split,i,classify(r)] += 1
            incoming[split,j] += 1
            details.append(dict(**info,**r))
        for (split,i),r in sources.items():
            if incoming[split,i]>r['ordered'] or any(counts[split,i,k]!=r[k] for k in CLASSES):
                raise ValueError(f'Unpaired segment classifications in {case}/{split}/{i}.')
    if refs:
        raise ValueError('Unexpected overlap controls.')
    dest.mkdir(parents=True,exist_ok=True)
    table(dest/'spatial_segments.csv',summary)
    table(dest/'spatial_missed.csv',details)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--reference',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest,cfg.reference)
