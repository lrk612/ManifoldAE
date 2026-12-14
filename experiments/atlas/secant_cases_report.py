"""Check measured violations against the full paired evaluation before interpreting them."""
import argparse
from itertools import product
from pathlib import Path

from regression_report import CASES
from report import HERE,rows,table
from return_tracks_report import PROJECTED


FIELDS = 'split expert sites tag pairs bad added nonpositive compressed obstructed collapsed worst'
TAGS = ('base','field','margin',*PROJECTED[1:])


def collect(root,dest,reference=HERE/'results'):
    # Compare against two independent full-model replays, with different batching.
    ctrls = {}
    for study,keep in [('bounded',TAGS[:3]),('projected',PROJECTED[1:])]:
        for r in rows(reference/(study+'_charts.csv')):
            if r['tag'] not in keep:
                continue
            key = r['case'],r['split'],r['tag'],int(r['expert'])
            if key in ctrls:
                raise ValueError(f'Duplicate reference {key}.')
            ctrls[key] = r
    batch = []
    for case,K in CASES.items():
        path = root/'studyDO'/case/'secants.csv'
        records = rows(path)
        splits = {key[1] for key in ctrls if key[0]==case}
        ref = {(r['split'],r['tag'],int(r['expert'])):r for r in records}
        if len(ref)!=len(records) or set(ref)!=set(product(splits,TAGS,range(K))):
            raise ValueError(f'Incomplete chord counts in {path}.')
        for (split,tag,i),r in ref.items():
            if r.keys()!=set(FIELDS.split()) or None in r.values():
                raise ValueError(f'Malformed chord counts in {path}.')
            old = ctrls.pop((case,split,tag,i))
            before = int(ref[split,'base',i]['bad'])
            n,p,b,a = (int(r[k]) for k in ('sites','pairs','bad','added'))
            h,c,t,f = (int(r[k]) for k in ('nonpositive','compressed','obstructed','collapsed'))
            worst = float(r['worst'])
            if (n!=int(old['test_support']) or p!=int(old['test_pairs']) or b!=int(old['test_bad'])
                    or not max(0,b-before)<=a<=min(b,p-before) or tag=='base' and a
                    or not 0<=min(h,c,t)<=max(h,c,t)<=b or not 0<=f<=p
                    or not 0<=worst<float('inf') or bool(t)!=(worst>=1.)):
                raise ValueError(f'Invalid chord groups: {case} {split} {tag} {i}.')
            batch.append(dict(case=case,**r))
    if ctrls:
        raise ValueError('Unpaired chart controls.')
    dest.mkdir(parents=True,exist_ok=True)
    table(dest/'projected_secants.csv',batch)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--reference',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest,cfg.reference)
