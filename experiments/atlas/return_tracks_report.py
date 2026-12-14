"""Validate paired trajectory scores, revisit every training pair and retain failed charts."""
import argparse
from itertools import product
import math
from pathlib import Path

from domain_report import compare
from gate_direction_report import controls,paired_tracks
from mesh_direction_report import read
from regression_report import CASES
from report import HERE,rows,table
from return_frame_report import TAGS as RETURNS,training
from spatial_report import STUDIES
from spatial_training_report import overlap,read as replay


BOUNDED = ('base','code','field','margin')
PROJECTED = ('base','second','matched','aligned')
SELECTION = ('base','admit','preserve')
PROSPECTIVE = ('20270314','20270321')
SCHEMA = set('tag expert n normals centers width before shrink after'.split())
RUNS = {'return_tracks':('CP','CQ','CR','CS','CT','CU'),
        'bounded':('DD','CW','CX','CY','CZ','DA'),
        'projected':('DN','DG','DH','DI','DJ','DK'),
        'selection':('DQ','DR','DS','DT','DU','DV')}


def shifts(path,K):
    records = read(path,SCHEMA)
    group = {(r['tag'],int(r['expert'])):r for r in records}
    if len(records)!=len(group) or set(group)!=set(product(BOUNDED[1:],range(K))):
        raise ValueError(f'Missing or repeated shift fit in {path}.')
    for (tag,k),r in group.items():
        n,c,g = (int(r[t]) for t in ('n','centers','normals'))
        b,a,s = (float(r[t]) for t in ('before','after','shrink'))
        if (float(r['width'])<=0 or c>min(n,64) or g>n*K or tag!='margin' and g
                or not 0<s<=1 or a>.50000001 or not math.isclose(a,b*s,abs_tol=1.e-9)
                or not math.isclose(s,min(1.,.5/max(b,1.e-12)),abs_tol=1.e-9)
                or c==0 and b):
            raise ValueError(f'Invalid bounds for {path}/{tag}/{k}.')
        compare(r,group['field',k],'n',0.)
        if tag=='margin':
            compare(r,group['field',k],'centers width',0.)
            if not g:
                compare(r,group['field',k],'before after shrink',1.e-9)
    return records


def inspect(folder,K,case,ref,tags):
    pairs = replay(folder,'audit',expert=range(K),tag=tags[1:])
    for (i,tag),r in pairs.items():
        old = ref[case,i]
        compare(r,old,'sites ties old_errors pairs old_bad',0.)
        for key,total in [('errors',r['sites']),('bad',r['pairs'])]:
            a,b,c = r['old_'+key],r[key],r['added_'+key]
            if not max(0,b-a)<=c<=min(b,total-a):
                raise ValueError(f'Invalid {key} changes in {folder}.')
        if tag=='local':
            compare(r,old,'errors bad added_errors added_bad',0.)
    return list(pairs.values())


def collect(root,dest,reference=HERE/'results',*,study):
    train,old,new,probe,double,draw = RUNS[study]
    raw = study=='return_tracks'
    tags = {'return_tracks':RETURNS,'bounded':BOUNDED,'projected':PROJECTED,'selection':SELECTION}[study]
    parents = ('base','local') if raw else ('base',)
    studies = {old:STUDIES['BX'],new:STUDIES['BY']}
    if study=='selection':
        extra = {seed:(20000,19990,None) for seed in PROSPECTIVE}
        studies[new] = {**studies[new],'lorenz':{**studies[new]['lorenz'],**extra}}
    changed = tags[1:] if study in ('selection','projected') else ()
    unguarded = () if study=='selection' else set(tags)-set(parents)
    data = paired_tracks(root,tags,studies,double,draw,unguarded,changed_codes=changed)
    data.update(fit=[],overlap=[],audit=[])
    ref = {(r['case'],int(r['expert'])):r for r in rows(reference/'spatial_audit.csv')
           if r['tag']=='local'}
    for case,K in CASES.items():
        name = 'ks' if case.startswith('ks') else 'lorenz'
        info = dict(case=case,name=name,K=K,d=2)
        folder = root/('study'+train)/case
        audit = inspect(folder,K,case,ref,tags)
        if study=='selection':
            from selection_report import choices
            fit = choices(root/'studyDP'/case/'choices.csv',K,audit=audit)
        elif raw:
            size = 4096 if name=='ks' else 5000
            fit,_ = training(folder,K,size=size,file='fit.csv')
            support = {r['expert']:r['train_support'] for r in data['charts']
                       if r['case']==case and r['tag']=='base'}
            if any(r['n']!=support[r['expert']] for r in fit):
                raise ValueError(f'Different return sample set in {folder}.')
        else:
            fit = shifts(folder/'fit.csv',K)
            if study=='projected':
                baseline = shifts(root/'studyDD'/case/'fit.csv',K)
                for r,q in zip(fit,baseline):
                    compare(r,q,' '.join(SCHEMA),1.e-8)
            sites = {r['expert']:r['sites']-r['ties'] for r in audit}
            if any(int(r['n'])!=sites[int(r['expert'])] for r in fit):
                raise ValueError(f'Different fitting archive in {folder}.')
        stats = overlap(root/('study'+probe)/case,K,name,tags=tags,scan=False)
        for key,batch,run in [('fit',fit,train),('audit',audit,train),('overlap',stats,probe)]:
            source = 'DP' if study=='selection' and key=='fit' else run
            data[key].extend(dict(study=source,**info,**r) for r in batch)
    paired = {k:[r for r in v if r.get('split') not in PROSPECTIVE] for k,v in data.items()}
    for tag in parents:
        controls(paired,reference,tag)
    if study=='projected':
        # The same frozen fits were already recorded by the bounded study.
        del data['fit']
    dest.mkdir(parents=True,exist_ok=True)
    for key,batch in data.items():
        table(dest/f'{study}_{key}.csv',batch)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--reference',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    for study in RUNS:
        collect(cfg.root,cfg.dest,cfg.reference,study=study)
