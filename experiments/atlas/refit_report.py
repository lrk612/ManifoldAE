"""Audit the decoder refit with the screened coordinates as the repeated control."""
import argparse
from pathlib import Path

from boundary_report import paired
from direction_report import controls,verify_draws
from regression_report import CASES,gather
from report import HERE,rows,table


TAGS = ('obs_cov','code_cov','noise_cov')


def intervals(root,data):
    """Reconcile each cap with the independent secant and Hermite endpoint audits."""
    cuts = {(r['case'],r['split'],r['expert'],r['tag']):r for r in data['charts']}
    ties = {(r['case'],r['split'],r['tag']):r for r in data['boundary'] if r['policy']=='hermite'}
    for case,K in CASES.items():
        name = 'ks' if case.startswith('ks') else 'lorenz'
        expected = {(s,i) for c,s,i,t in cuts if c==case and t=='base'}
        fixed = {}
        for row in rows(root/'studyBJ'/case/'interval.csv'):
            split,i = row['split'],row['expert']
            expected.remove((split,i))
            if row['name']!=name or not 0<=int(i)<K:
                raise ValueError('Changed expert or dataset.')
            for tag,key in (('base','old'),('noise_cov','new')):
                ref = cuts[case,split,i,tag]
                seam = ties[case,split,tag]
                if (row['pairs']!=ref['test_pairs'] or row[key+'_bad']!=ref['test_bad']
                        or row['visible']!=seam['valid'] or row[key+'_fail']!=seam['tie_fail']):
                    raise ValueError('Different secants or different Hermite ties.')
            a,b,n = (int(row[k]) for k in ('old_bad','new_bad','added'))
            d,e,r,l = (int(row[k]) for k in ('old_fail','new_fail','repaired','lost'))
            low,high = float(row['need']),float(row['cap'])
            if (not max(0,b-a)<=n<=min(b,int(row['pairs'])-a)
                    or not 0<=r<=d or not 0<=l<=e or d-r+l!=e or not 0<=int(row['sides'])<=r
                    or not 0<=low<=1 or not 0<=high<=1 or (low>0)!=bool(int(row['sides']))
                    or (not n and high!=1.) or int(row['conflict'])!=int(low>high+1.e-8)
                    or fixed.setdefault(split,(r,l))!=(r,l)):
                raise ValueError('Inconsistent feasibility interval.')
            yield dict(case=case,**row)
        if expected:
            raise ValueError('Incomplete scale audit.')


def collect(root,dest,reference=HERE/'results'):
    studies = {'BG':TAGS}
    data = gather(root,studies)
    tags = ('base',*TAGS)
    data['boundary'],data['noise'] = paired(root,data['scores'],studies,{'BH':tags},'BH')
    controls(data,reference,prefix='observed',anchor='raw_safe')
    data['draws'] = verify_draws(root,reference,'studyBI',tags,prefix='observed',anchor='raw_safe')
    limits = list(intervals(root,data))
    dest.mkdir(parents=True,exist_ok=True)
    for name,batch in data.items():
        for r in batch:
            r['tag'] = 'raw_safe' if r['tag']=='base' else 'raw_'+r['tag']
            if r.get('study')=='base':
                r['study'] = 'BB'
        table(dest/f'refit_{name}.csv',batch)
    table(dest/'refit_interval.csv',limits)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--reference',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest,cfg.reference)
