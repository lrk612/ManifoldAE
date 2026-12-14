"""Check matched switch locations and signed contributions to KS transition errors."""
import argparse
from itertools import product
import math
from pathlib import Path

from domain_report import compare
from report import HERE,rows,table


CASES = ('ks','ksd')
SPLITS = ('standard','bursts')
TAGS = ('noise_cov','transfer','tangent','screen','screen_c1')
PARTS = ('source','shift','target')
INDICES = 'switches track edge endpoint frame source target in_both old_in_target new_in_target'
FIELDS = set(('split tag winner '+INDICES+' old_c1 new_c1 old_num new_num old_denom new_denom '
              'denom_ratio shift_distance delta_norm closure denom_c1 c1_closure').split())
FIELDS.update(f'{part}_{k}' for part in PARTS for k in ('norm','proj','perp','new_proj','c1'))


def equal(x,y):
    if not math.isclose(x,y,rel_tol=1.e-9,abs_tol=1.e-10):
        raise ValueError(f'Inconsistent decomposition: {x} vs {y}')


def check(r,ref):
    if set(r)!=FIELDS or None in r.values():
        raise ValueError('Unexpected shift diagnostics.')
    count,track,edge,side,frame,i,j,*flags = (int(r[k]) for k in INDICES.split())
    n = int(ref['n'])
    runs = n-int(ref['edges'])
    if (not 0<count==int(ref['switches']) or n%runs or not 0<=track<runs
            or not 0<=edge<n//runs-1 or frame!=edge+side or i==j
            or not 0<=min(i,j)<=max(i,j)<int(ref['K']) or not {side,*flags}<={0,1}):
        raise ValueError('Invalid switch position, direction or candidate membership.')
    v = {k:float(r[k]) for k in FIELDS-{'split','tag','winner'}}
    if (not all(math.isfinite(a) for a in v.values()) or
            any(a<0 for k,a in v.items() if not k.endswith(('_proj','_c1')))
            or max(v['closure'],v['c1_closure'])>1.e-8):
        raise ValueError('Invalid value or failed closure check.')
    a,b = v['old_denom'],v['new_denom']
    u,w,d = v['old_num'],v['new_num'],v['delta_norm']
    if min(a,b)<=0 or not abs(u-w)-1.e-9<=d<=u+w+1.e-9:
        raise ValueError('Invalid source derivative or residual change.')
    equal(v['old_c1'],u/a)
    equal(v['new_c1'],w/b)
    equal(v['denom_ratio'],b/a)
    equal(v['denom_c1'],u*(1/b-1/a))
    for k in PARTS:
        norm,proj,perp,final = (v[k+'_'+s] for s in ('norm','proj','perp','new_proj'))
        equal(math.hypot(proj,perp),norm)
        if abs(final)>norm+1.e-9:
            raise ValueError('Projection exceeds component length.')
        # R_old + R_new = 2 R_new - delta, so each signed term is recoverable.
        equal(v[k+'_c1']*b*(u+w),2*w*final-d*proj)
    equal(sum(v[k+'_proj'] for k in PARTS),d)
    equal(2*w*sum(v[k+'_new_proj'] for k in PARTS),w*w-u*u+d*d)
    equal(v['denom_c1']+sum(v[k+'_c1'] for k in PARTS),v['new_c1']-v['old_c1'])


def collect(root,dest):
    base = [r for r in rows(HERE/'results/observed_scores.csv') if r['tag']=='raw_safe'
            and r['case'] in CASES and r['split'] in SPLITS]
    refs = {(r['case'],r['split']):r for r in base}
    if len(base)!=len(refs) or set(refs)!=set(product(CASES,SPLITS)):
        raise ValueError('Missing or duplicate screened-encoder controls.')
    out = []
    for case in CASES:
        records = rows(root/'studyBO'/case/'changes.csv')
        batch = {(r['split'],r['tag'],r['winner']):r for r in records}
        if len(batch)!=len(records) or set(batch)!=set(product(SPLITS,TAGS,('old','new'))):
            raise ValueError(f'Incomplete or duplicate {case} comparisons.')
        for split in SPLITS:
            ref = refs[case,split]
            previous = {}
            for tag in TAGS:
                old,new = (batch[split,tag,w] for w in ('old','new'))
                for r in (old,new):
                    check(r,ref)
                    key = tuple(r[k] for k in ('track','frame','source','target'))
                    compare(r,previous.setdefault(key,r),'in_both old_in_target old_num old_denom',1.e-9)
                    out.append(dict(case=case,**r))
                compare(old,batch[split,TAGS[0],'old'],
                        'track edge endpoint source target old_num old_denom',1.e-9)
                # Earlier endpoint scores used float32, while this audit uses float64.
                if (not math.isclose(float(old['old_c1']),float(ref['transition_c1_max']),
                                     rel_tol=1.e-5,abs_tol=1.e-6)
                        or float(old['old_c1'])+1.e-9<float(new['old_c1'])
                        or float(new['new_c1'])+1.e-9<float(old['new_c1'])):
                    raise ValueError(f'Incorrect worst location or control in {case}/{split}/{tag}')
                if all(old[k]==new[k] for k in ('track','frame','source','target')):
                    compare(old,new,' '.join(FIELDS-{'winner','edge','endpoint'}),1.e-9)
    dest.mkdir(parents=True,exist_ok=True)
    table(dest/'scale_changes.csv',out)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
