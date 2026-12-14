"""Pair observed-state transfer results with the fixed field and series controls."""
import argparse
import math
from pathlib import Path

from domain_report import compare
from report import HERE,rows,table
from step_report import paired


FIELDS = ('fhn_stable','lo','cylinder')
NAMES = (*FIELDS,'ausgrid','london','pedestrian','traffic','solar','appliances',
         'etth1','ettm1','weather','camel','sdwpf')
TAGS = ('base','step','relative')
FIXED = 'name K d n points edges secants switches dual'.split()


def score(r):
    if any(not 0<=float(v)<math.inf for k,v in r.items() if k not in ('name','group','tag')):
        raise ValueError('Invalid transfer metric.')
    n,K,d,m = (int(r[k]) for k in ('n','K','d','edges'))
    if (n!=int(r['points']) or K!=2*d or not 0<m<=n*(n-1)//2
            or not 0<=int(r['dual_ok'])<=int(r['dual'])<=n
            or not int(r['dual_ok'])<=int(r['two_ok'])<=int(r['any_ok'])<=n
            or float(r['best_rms'])>float(r['owner_rms'])+1.e-7):
        raise ValueError('Inconsistent held-out coverage.')
    if (not 0<=int(r['actual_pair'])<=int(r['two_common'])<=int(r['one_common'])
            <=int(r['each'])<=int(r['switches'])<=m
            or not 0<=int(r['bad'])<=int(r['secants'])<=K*m
            or int(r['secants'])<m-int(r['switches'])):
        raise ValueError('Inconsistent switch or secant counts.')
    if r['name'] in FIELDS:
        # Fields use all frames for edge tests and at most 1,000 for reconstruction.
        for key,mode in [('soft','soft_nrmse'),('owner_rms','hard_nrmse')]:
            value,subset = float(r[key]),float(r[mode])
            if subset>value*math.sqrt(n/min(n,1000))+2.e-6 or (n<=1000 and abs(subset-value)>2.e-6):
                raise ValueError('Reconstruction and full-track errors disagree.')


def guard(log,K,train):
    if sorted(int(r['expert']) for r in log)!=list(range(K)) or sum(int(r['sites']) for r in log)<train:
        raise ValueError('Incomplete training cover.')
    for r in log:
        n,m = int(r['sites']),int(r['edges'])
        alpha = float(r['alpha'])
        if (not 0<=n<=train or not 0<=m<=n*(n-1)//2 or alpha not in (0.,1.,.5,.25,.125)
                or not 0<=int(r['next_errors'])<=int(r['errors'])<=n
                or not 0<=int(r['next_bad'])<=int(r['bad'])<=m):
            raise ValueError('Invalid step or training counts.')
        if n:
            if not 0<=float(r['next_rms'])<=float(r['rms'])<math.inf:
                raise ValueError('Training RMS increased.')
        elif alpha or r['rms'] or r['next_rms']:
            raise ValueError('Unused expert has a step or RMS.')
        if not alpha and any(r['next_'+k]!=r[k] for k in ('errors','bad','rms')):
            raise ValueError('Zero step changed training results.')


def collect(root,dest,reference=HERE/'results'):
    base = [r for r in rows(reference/'step_transfer.csv') if r['tag']=='base']
    old = {r['name']:r for r in base}
    original = rows(reference/'step_guard.csv')
    training = {(r['name'],r['expert']):r for r in original}
    if len(old)!=len(base) or set(old)!=set(NAMES[1:]) or len(training)!=len(original):
        raise ValueError('Missing or duplicate transfer controls.')
    scores,guards = [],[]
    for name in NAMES:
        folder = root/'studyBE'/name
        batch,log = rows(folder/'scores.csv'),rows(folder/'guard.csv')
        paired(batch,TAGS,FIXED)
        models = {r['tag']:r for r in batch}
        ref = models['base']
        group = 'field' if name in FIELDS else old[name]['group']
        keys = set(old['lo'])-({'group'} if name in FIELDS else {'soft_nrmse','hard_nrmse'})
        for r in batch:
            if r.keys()!=keys or r['name']!=name or r.get('group','field')!=group:
                raise ValueError(f'Wrong system, group or score schema for {name}.')
            score(r)
        if any(r.keys()!=original[0].keys()-{'name'} for r in log):
            raise ValueError(f'Wrong guard schema for {name}.')
        guard(log,int(ref['K']),4096 if name in FIELDS else 8192)
        if name=='fhn_stable':
            # Use the same 1,000 frames for reconstruction. This test draws
            # generation references from that subset, not the entire track.
            field, = (r for r in rows(reference/'matched_fields.csv')
                      if (r['run'],r['name'],r['model'])==('matched',name,'refined'))
            compare(ref,dict(field,n=field['frames'],edges=1023),
                    'n edges switches soft_nrmse hard_nrmse',2.e-7)
        else:
            compare(ref,old[name],' '.join(k for k,v in old[name].items() if v and k!='group'),2.e-6)
            for r in log:
                compare(r,training.pop((name,r['expert'])),'sites edges errors bad rms',2.e-6)
        # A uniform extreme step reproduces the corresponding entire model.
        for a,tag in [(0.,'base'),(1.,'step')]:
            if all(float(r['alpha'])==a for r in log):
                compare(models['relative'],models[tag],' '.join(k for k in ref if k!='tag'),2.e-6)
        scores.extend({'group':group,**r} for r in batch)
        guards.extend(dict(name=name,**r) for r in log)
    if training or len(scores)!=42 or len(guards)!=148:
        raise ValueError('Incomplete transfer audit.')
    dest.mkdir(parents=True,exist_ok=True)
    table(dest/'observed_transfer.csv',scores)
    table(dest/'observed_guard.csv',guards)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--reference',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest,cfg.reference)
