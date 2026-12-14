"""Check bounded shifts against matching training supports and independent test splits."""
import argparse
from itertools import product
from pathlib import Path

from chord_mesh_report import FIELDS,SEEDS
from domain_report import compare
from mesh_direction_report import DOMAIN,EXPERTS,FIXED,check_mesh,read
import observed_transfer_report as transfer
from report import HERE,rows,table
from return_tracks_report import BOUNDED,PROJECTED,SCHEMA,shifts
from step_report import paired


def meshes(root,reference,*,projected=False):
    study,tags = ('DL',PROJECTED) if projected else ('DE',BOUNDED)
    refs = {(int(r['seed']),r['name']):r for r in rows(reference/'spatial_mesh.csv')
            if r['tag']=='base'}
    sizes = {(int(r['seed']),r['name'],r['expert']):r['n']
             for r in rows(reference/'spatial_mesh_strength.csv') if r['tag']=='constant'}
    scores,fits = [],[]
    for seed,name in product(SEEDS,EXPERTS):
        folder = root/('study'+study)/str(seed)/name
        info = dict(name=name,seed=seed,K=EXPERTS[name],d=1 if name=='circle' else 2)
        ref = refs[seed,name]
        records = shifts(folder/'strength.csv',EXPERTS[name])
        if any(r['n']!=sizes[seed,name,r['expert']] for r in records):
            raise ValueError('Changed training domains.')
        if projected:
            controls = shifts(root/'studyDE'/str(seed)/name/'strength.csv',EXPERTS[name])
            for r,q in zip(records,controls):
                compare(r,q,' '.join(SCHEMA),1.e-8)
        fits.extend(dict(study=study,**info,**r) for r in records)
        batch = read(folder/'metrics.csv',FIELDS)
        paired(batch,tags,DOMAIN.split())
        for r in batch:
            if any(r[k]!=str(v) for k,v in info.items()):
                raise ValueError('Invalid shape or seed.')
            check_mesh(dict(r,tag='raw_step'),ref,'BC')
            if not projected:
                compare(r,ref,FIXED+' exact_rms',1.e-9)
            if r['tag']=='base':
                compare(r,ref,' '.join(sorted(FIELDS)),1.e-9)
            scores.append(dict(study=study,**r))
    if projected:
        return dict(mesh=scores)
    return dict(mesh=scores,mesh_fit=fits)


def series(root,reference):
    refs = {r['name']:r for r in rows(reference/'observed_transfer.csv') if r['tag']=='relative'}
    original = {(r['name'],r['expert']):r for r in rows(reference/'observed_guard.csv')}
    scores,records,guards = [],[],[]
    for name in transfer.NAMES:
        folder = root/'studyDC'/name
        ref = refs[name]
        batch,log = rows(folder/'scores.csv'),rows(folder/'guard.csv')
        paired(batch,BOUNDED,transfer.FIXED)
        keys = ref.keys()-({'group'} if name in transfer.FIELDS else {'soft_nrmse','hard_nrmse'})
        for r in batch:
            if r.keys()!=keys or r['name']!=name or r.get('group','field')!=ref['group']:
                raise ValueError(f'Wrong system or schema in {folder}.')
            transfer.score(r)
            if r['tag']=='base':
                compare(dict(r,tag='relative'),ref,' '.join(keys),2.e-6)
            scores.append({'group':ref['group'],**r})
        K = int(ref['K'])
        transfer.guard(log,K,4096 if name in transfer.FIELDS else 8192)
        for r in log:
            old = original.pop((name,r['expert']))
            compare(r,old,' '.join(r.keys()-{'next_bad'}),2.e-6)
            guards.append(dict(name=name,**r,reference_bad=old['next_bad']))
        sites = {r['expert']:r['sites'] for r in log}
        info = {k:ref[k] for k in ('group','name','K','d')}
        for r in shifts(folder/'fit.csv',K):
            if r['n']!=sites[r['expert']]:
                raise ValueError(f'Different training sites for {name}.')
            records.append(dict(**info,**r))
    if original or len(records)!=444 or len(scores)!=56:
        raise ValueError('Incomplete field or series comparison.')
    return dict(transfer=scores,transfer_fit=records,guard=guards)


def collect(root,dest,reference=HERE/'results'):
    data = {**meshes(root,reference),**series(root,reference)}
    dest.mkdir(parents=True,exist_ok=True)
    for key,batch in data.items():
        table(dest/f'bounded_{key}.csv',batch)
    table(dest/'projected_mesh.csv',meshes(root,reference,projected=True)['mesh'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--reference',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest,cfg.reference)
