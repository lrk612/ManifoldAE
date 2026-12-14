"""Pair tangent and curvature trials with the matching baselines, including failed fits."""
import argparse
from itertools import product
import math
from pathlib import Path

from chord_mesh_report import FIELDS,SEEDS
from domain_report import compare
from gate_direction_report import paired_tracks
from mesh_direction_report import DOMAIN,EXPERTS,check_mesh,read
from regression_report import CASES
from report import HERE,rows,table
from return_tracks_report import PROSPECTIVE,inspect
from spatial_report import STUDIES
from spatial_training_report import overlap
from step_report import paired


TRIALS = {
    'midplane':(('base','field','frame','matched','paired'),'EB EC ED EE EF EG EH'),
    'curvature':(('base','fixed','adaptive','second','damped','light'),'EI EJ EK EL EM EN EO')
}
CONTROLS = dict(base='selection',field='bounded',matched='projected',second='projected')


def fitting(path,trial,K,sizes):
    batch = rows(path)
    count = 2 if trial=='curvature' else 1
    key = {(int(r['expert']),int(r.get('stage',1))) for r in batch}
    if key!=set(product(range(K),range(1,count+1))) or len(batch)!=K*count:
        raise ValueError(f'Missing or duplicate fit at {path}.')
    for r in batch:
        if any(not 0<=float(v)<math.inf for v in r.values()):
            raise ValueError('Nonfinite or negative fitting statistic.')
        n = int(r['n'])
        if n!=sizes[int(r['expert'])] or not n:
            raise ValueError(f'Changed chart membership at {path}.')
        if trial=='curvature':
            if (float(r['strength'])>1 or float(r['gamma'])!=1.35
                    or float(r['light_gamma'])!=.135 or float(r['trace'])<=0
                    or int(r['stage'])==2 and float(r['strength'])!=1.):
                raise ValueError('Unexpected projection scale.')
            compare(r,dict(fixed_ridge=1.35*float(r['curvature'])*float(r['residual']),
                           light_ratio=.1*float(r['adaptive_ratio'])),'fixed_ridge light_ratio',1.e-10)
        else:
            if not (0<int(r['centers'])<=min(n,64) and float(r['width'])>0
                    and float(r['angle'])<=1. and int(r['pairs'])<=n*(K-1)
                    and float(r['after'])<=.50000001):
                raise ValueError('Invalid frame or displacement bound.')
            b = float(r['before'])
            compare(r,dict(shrink=min(1.,.5/max(b,1.e-12)),after=min(.5,b)),'shrink after',1.e-8)
    if trial=='midplane' and sum(int(r['pairs']) for r in batch)%2:
        raise ValueError('Unpaired training overlap.')
    return batch


def meshes(root,reference,trial,tags,study):
    ref = {}
    for tag in tags:
        if tag in CONTROLS:
            for r in rows(reference/(CONTROLS[tag]+'_mesh.csv')):
                if r['tag']==tag:
                    ref[int(r['seed']),r['name'],tag] = r
    n = {(int(r['seed']),r['name'],int(r['expert'])):int(r['n'])
         for r in rows(reference/'bounded_mesh_fit.csv') if r['tag']=='field'}
    fits,scores = [],[]
    for seed,name in product(SEEDS,EXPERTS):
        folder = root/('study'+study)/str(seed)/name
        K = EXPERTS[name]
        sizes = {k:n[seed,name,k] for k in range(K)}
        fit = fitting(folder/'strength.csv',trial,K,sizes)
        info = dict(seed=seed,name=name,K=K,d=1 if name=='circle' else 2)
        fits.extend(dict(study=study,**info,**r) for r in fit)
        batch = read(folder/'metrics.csv',FIELDS)
        paired(batch,tags,DOMAIN.split())
        for r in batch:
            if any(r[k]!=str(v) for k,v in info.items()):
                raise ValueError('Inconsistent mesh seed or dimensions.')
            check_mesh(dict(r,tag='raw_step'),ref[seed,name,'base'],'BC')
            if r['tag'] in CONTROLS:
                compare(r,ref[seed,name,r['tag']],' '.join(sorted(FIELDS)),1.e-8)
            scores.append(dict(study=study,**r))
    return scores,fits


def controls(data,tags,reference):
    for key,extra in [('scores',()),('charts',('expert',)),('boundary',('policy',)),
                      ('draws',()),('overlap',()),('precision',())]:
        axes = ('case','seed' if key=='draws' else 'split',*extra)
        def index(r):
            return tuple(str(r[k]) for k in axes)
        for tag in tags:
            if tag not in CONTROLS:
                continue
            refs = {index(r):r for r in rows(reference/f'{CONTROLS[tag]}_{key}.csv') if r['tag']==tag}
            for r in data[key]:
                if r['tag']!=tag or tag!='base' and r.get('split') in PROSPECTIVE:
                    continue
                prior = refs.pop(index(r))
                if prior.keys()!=r.keys():
                    raise ValueError('Changed control schema.')
                compare({k:str(v) for k,v in r.items()},prior,' '.join(r.keys()-{'study'}),1.e-8)
            if refs:
                raise ValueError('Missing paired trajectory baseline.')


def collect(root,dest,reference=HERE/'results'):
    dest.mkdir(exist_ok=True,parents=True)
    anchor = {(r['case'],int(r['expert'])):r for r in rows(reference/'spatial_audit.csv')
              if r['tag']=='local'}
    for trial,(tags,codes) in TRIALS.items():
        train,old,new,probe,double,draw,mesh = codes.split()
        extra = {seed:(20000,19990,None) for seed in PROSPECTIVE}
        studies = {old:STUDIES['BX'],new:{**STUDIES['BY'],'lorenz':{**STUDIES['BY']['lorenz'],**extra}}}
        changed = set(tags)-{'base','field','frame'}
        data = paired_tracks(root,tags,studies,double,draw,tags[1:],changed_codes=changed)
        data.update(fit=[],audit=[],overlap=[])
        for case,K in CASES.items():
            name = 'ks' if case.startswith('ks') else 'lorenz'
            info = dict(case=case,name=name,K=K,d=2)
            folder = root/('study'+train)/case
            audit = inspect(folder,K,case,anchor,tags)
            sites = {r['expert']:r['sites']-r['ties'] for r in audit}
            fit = fitting(folder/'fit.csv',trial,K,sites)
            cross = overlap(root/('study'+probe)/case,K,name,tags=tags,scan=False)
            for key,batch,study in [('fit',fit,train),('audit',audit,train),('overlap',cross,probe)]:
                data[key].extend(dict(study=study,**info,**r) for r in batch)
        controls(data,tags,reference)
        data['mesh'],data['mesh_fit'] = meshes(root,reference,trial,tags,mesh)
        for key,batch in data.items():
            table(dest/f'{trial}_{key}.csv',batch)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
