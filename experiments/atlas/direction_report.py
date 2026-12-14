"""Pair directional decoder penalties with the fixed-code regression controls."""
import argparse
from pathlib import Path

from boundary_report import draws,paired
from domain_report import compare
from regression_report import gather
from report import HERE,rows,table


TAGS = ('normal_cov','along_cov','preserve_cov','matched_cov')
KEYS = dict(scores='',charts='expert',tangent='basis',boundary='policy',noise='')


def controls(data,reference,*,prefix='regression',anchor='base'):
    """The repeated base anchors all fixed coordinates, gate roots and noise draws."""
    for name,extra in KEYS.items():
        fields = ('case split '+extra).split()
        def index(batch,tag):
            base = [r for r in batch if r['tag']==tag]
            out = {tuple(r[k] for k in fields):r for r in base}
            if len(out)!=len(base):
                raise ValueError(f'Duplicate {name} control.')
            return out
        old = index(rows(reference/f'{prefix}_{name}.csv'),anchor)
        new = index(data[name],'base')
        if old.keys()!=new.keys():
            raise ValueError(f'Different {name} controls.')
        for key,r in new.items():
            if r.keys()!=old[key].keys():
                raise ValueError(f'Changed {name} schema.')
            fields = set(r)
            if anchor!='base':
                # Counts relative to the new anchor must now be zero.
                fields -= {'tag','study','rescued','damaged'}
                if any(int(r.get(k,0)) for k in ('rescued','damaged')):
                    raise ValueError('Repeated control changed its predictions.')
            compare(r,old[key],' '.join(sorted(fields)),1.e-9)


def fits(batch,reference):
    refs = [r for r in rows(reference/'regression_fit.csv') if r['tag'] in ('code_cov','noise_cov')]
    old = {(r['case'],r['expert'],r['tag']):r for r in refs}
    if len(old)!=len(refs) or 2*len(old)!=len(batch):
        raise ValueError('Expected both covariance controls for every expert.')
    first = {}
    for r in batch:
        key = r['case'],r['expert']
        clean,noisy = (old[(*key,t)] for t in ('code_cov','noise_cov'))
        for ref in (clean,noisy):
            if ref['study']!='AU':
                raise ValueError('Expected the original conditional fits.')
            compare(r,ref,'name K d n expanded centers switches before',1.e-9)
        compare(r,first.setdefault(key,r),'normal_fraction weak',1.e-10)
        if not 0<=float(r['normal_fraction'])<=1 or not 0<=int(r['weak'])<=int(r['expanded']):
            raise ValueError('Invalid local normal fraction or weak-neighborhood count.')
        # With fixed targets, all three added covariances lie between zero and
        # the full noise covariance. The tangent-preserving target also changes.
        if r['tag']!='preserve_cov':
            for field in ('explained','p05'):
                if not float(noisy[field])-1.e-6<=float(r[field])<=float(clean[field])+1.e-6:
                    raise ValueError('Directional explained variance outside the control bounds.')


def collect(root,dest,reference=HERE/'results'):
    studies = {'AX':TAGS}
    data = gather(root,studies)
    data['boundary'],data['noise'] = paired(root,data['scores'],studies,{'AY':('base',*TAGS)},'AY')
    controls(data,reference)
    fits(data['fit'],reference)
    data['draws'] = verify_draws(root,reference,'studyBA',('base',*TAGS))
    dest.mkdir(parents=True,exist_ok=True)
    for name,batch in data.items():
        table(dest/f'direction_{name}.csv',batch)


def verify_draws(root,reference,study,tags,*,prefix='regression',anchor='base'):
    records = draws(root,study,tags)
    refs = {(r['case'],r['seed']):r for r in rows(reference/f'{prefix}_draws.csv')
            if r['tag']==anchor}
    for r in records:
        if r['tag']=='base':
            compare(r,refs.pop((r['case'],r['seed'])),'name K soft_w1 hard_w1',1.e-8)
    if refs:
        raise ValueError('Missing reference noise draws.')
    return records


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--reference',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest,cfg.reference)
