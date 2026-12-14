"""Pair a shared surface and its two support controls on the same decoded points."""
import argparse
from itertools import product
from pathlib import Path

from chord_mesh_report import FIELDS,SEEDS
from domain_report import compare
from mesh_direction_report import DOMAIN,EXPERTS,FIXED,check_mesh,read
from regression_report import CASES
from report import HERE,rows,table
from return_tracks_report import PROSPECTIVE,inspect
from scale_report import gather
from scale_report import read as indexed
from spatial_report import STUDIES
from step_report import paired


FULL = ('base','plane','quadratic')
WINDOW = ('base','scaled','trimmed')
FIT = 'n centers neighbors width spacing length normal_rms fit_rms'
SUPPORT = 'sites extrapolated majority uncovered retained'


def fit(original,window,sites):
    a, = read(original,set(FIT.split()))
    b, = read(window,set((FIT+' '+SUPPORT).split()))
    compare(a,b,FIT,1.e-10)
    n,total,majority,empty = (int(b[k]) for k in ('n','sites','majority','uncovered'))
    if (int(a['centers'])!=192 or int(a['neighbors'])!=64
            or min(float(a[k]) for k in ('width','spacing','length'))<=0
            or float(a['fit_rms'])>float(a['normal_rms'])+1.e-12):
        raise ValueError(f'Invalid shared fit in {original}.')
    compare(a,dict(width=.6*float(a['spacing'])),'width',1.e-12)
    if not n<=total==sites:
        raise ValueError(f'Changed fitting support in {window}.')
    # The recorded outside mass is conditional on the non-null Gaussian mixture.
    # Every uncovered site contributes exactly one, every majority site at least half.
    out = float(b['extrapolated'])*total
    if (not 0<=empty<=majority<=total or float(b['retained'])*total>total-empty+1.e-8
            or not .5*(majority+empty)-1.e-8<=out<=.5*(total+majority)+1.e-8):
        raise ValueError(f'Inconsistent extrapolation statistics in {window}.')
    return b


def tracks(root,study,double,tags,reference,layout):
    precise,log = {},[]
    for case in CASES:
        name = 'ks' if case.startswith('ks') else 'lorenz'
        splits = [s for batch in STUDIES.values() for s in batch[name]]
        if name=='lorenz':
            splits.extend(PROSPECTIVE)
        precise[case] = indexed(root/('study'+double)/case/'double.csv',split=splits,tag=tags)

    def endpoints(case,side,r):
        # The ordinary score and the switch audit are evaluated independently.
        high = precise[case][r['split'],r['tag']]
        if high['switch_count']!=r['switches']:
            raise ValueError('Changed switch counts in the independent replay.')
        keys = ('side_max','gap_max')
        if side['policy']=='line':
            error = lambda q:max(abs(float(side[k])-float(q[k])) for k in keys)
            log.append(dict(study=double,case=case,**high,native_error=error(r),
                            native_rejected=int(error(r)>2.e-7),replay_error=error(high)))
        return {**r,**{k:high[k] for k in keys}}

    data = gather(root,tags,studies={study:STUDIES['BX']},sampling=(study,()),
                  replay=endpoints,unguarded=tags[1:],layout=layout)
    del data['draws']
    data['precision'] = log
    for key,extra in [('scores',()),('charts',('expert',)),('boundary',('policy',))]:
        def index(r):
            return tuple(r[k] for k in ('case','split',*extra))
        refs = {index(r):r for r in rows(reference/f'spatial_{key}.csv')
                if r['study']=='BX' and r['tag']=='base'}
        for r in data[key]:
            if r['tag']!='base':
                continue
            ref = refs.pop(index(r))
            if r.keys()!=ref.keys():
                raise ValueError(f'Changed {key} control schema.')
            compare(r,ref,' '.join(ref.keys()-{'study'}),1.e-8)
        if refs:
            raise ValueError(f'Missing {key} controls.')
    return data


def collect(root,dest,reference=HERE/'results'):
    layout = {}
    for case in CASES:
        for (tag,),row in indexed(root/'studyFG'/case/'layout.csv',tag=FULL+WINDOW[1:]).items():
            failed = float(row['noisy_check'])>5.e-5
            if failed!=bool(int(row['above'])) or int(row['double_above']):
                raise ValueError('Inconsistent precision counts.')
            layout[case,tag] = dict(case=case,**row,native_rejected=int(failed))
    data = tracks(root,'ET','EW',FULL,reference,layout)
    for key,batch in tracks(root,'FA','FD',WINDOW,reference,layout).items():
        data[key].extend(r for r in batch if r['tag']!='base')
    data['layout'] = list(layout.values())
    data.update(audit=[],fit=[],mesh=[],mesh_fit=[])
    anchor = {(r['case'],int(r['expert'])):r for r in rows(reference/'spatial_audit.csv')
              if r['tag']=='local'}
    common = {}
    for case,K in CASES.items():
        name = 'ks' if case.startswith('ks') else 'lorenz'
        info = dict(case=case,name=name,K=K,d=2)
        for study,tags in [('ES',FULL),('EZ',WINDOW)]:
            batch = inspect(root/('study'+study)/case,K,case,anchor,tags)
            data['audit'].extend(dict(study=study,**info,**r) for r in batch)
        sites = sum(r['sites']-r['ties'] for r in batch if r['tag']=='trimmed')
        row = fit(root/'studyES'/case/'fit.csv',root/'studyEZ'/case/'fit.csv',sites)
        # The two checkpoints per system change decoding, not the fitted surface.
        compare(row,common.setdefault(name,row),FIT,1.e-10)
        data['fit'].append(dict(study='EZ',**info,**row))

    refs = {(r['seed'],r['name']):r for r in rows(reference/'spatial_mesh.csv')
            if r['tag']=='base'}
    sizes = {(int(r['seed']),r['name'],int(r['expert'])):int(r['n'])
             for r in rows(reference/'bounded_mesh_fit.csv') if r['tag']=='field'}
    for seed,name in product(SEEDS,EXPERTS):
        info = dict(seed=seed,name=name,K=EXPERTS[name],d=1 if name=='circle' else 2)
        folder = Path(str(seed))/name
        sites = sum(sizes[seed,name,i] for i in range(EXPERTS[name]))
        row = fit(root/'studyEY'/folder/'strength.csv',root/'studyFF'/folder/'strength.csv',sites)
        if int(row['n'])!=5000:
            raise ValueError('Changed mesh training set.')
        data['mesh_fit'].append(dict(study='FF',**info,**row))
        base = refs[str(seed),name]
        for study,tags in [('EY',FULL),('FF',WINDOW)]:
            batch = read(root/('study'+study)/folder/'metrics.csv',FIELDS)
            paired(batch,tags,DOMAIN.split())
            for r in batch:
                if any(r[k]!=str(v) for k,v in info.items()):
                    raise ValueError('Changed mesh or dimensions.')
                check_mesh(dict(r,tag='raw_step'),base,'BC')
                compare(r,base,FIXED,1.e-9)
                if r['tag']=='base':
                    compare(r,base,' '.join(FIELDS),1.e-8)
                    if study=='FF':
                        continue
                data['mesh'].append(dict(study=study,**r))
    dest.mkdir(parents=True,exist_ok=True)
    for key,batch in data.items():
        table(dest/f'shared_surface_{key}.csv',batch)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--reference',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest,cfg.reference)
