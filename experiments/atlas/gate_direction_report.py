"""Paired audit of unscreened direction fits, including every failed chart."""
import argparse
from pathlib import Path

from domain_report import compare
from gate_direction_mesh_report import FITTED,TAGS,strength
from regression_report import CASES
from report import HERE,rows,table
from scale_report import gather,read
from spatial_report import STUDIES
from spatial_training_report import overlap


def controls(data,reference,tag='base'):
    for key,extra in [('scores',()),('charts',('expert',)),('boundary',('policy',)),
                      ('draws',()),('overlap',())]:
        axes = ('case','seed' if key=='draws' else 'split',*extra)
        def index(r):
            return tuple(str(r[k]) for k in axes)
        refs = {index(r):r for r in rows(reference/f'spatial_{key}.csv') if r['tag']==tag}
        for r in data[key]:
            if r['tag']==tag:
                ref = refs.pop(index(r))
                omitted = {'missed_grid'} if key=='overlap' else set()
                if ref.keys()-omitted!=r.keys():
                    raise ValueError(f'Different schema for {key}.')
                compare({k:str(v) for k,v in r.items()},ref,' '.join(r.keys()-{'study'}),1.e-9)
        if refs:
            raise ValueError('Missing control.')


def paired_tracks(root,tags,studies,double,draw,unguarded,*,changed_codes=()):
    # These proposals have no training guard. Still check the precise number of
    # admitted charts and retain every train/test failure, including zero admissions.
    precise,log = {},[]
    for case in CASES:
        name = 'ks' if case.startswith('ks') else 'lorenz'
        splits = [s for systems in studies.values() for s in systems[name]]
        precise[case] = read(root/('study'+double)/case/'double.csv',split=splits,tag=tags)

    def replay(case,side,r):
        # Keep native scores, record failures against the original tolerance and
        # independently replay every directed switch in the precision of the tie audit.
        high = precise[case][r['split'],r['tag']]
        if high['switch_count']!=r['switches']:
            raise ValueError('Changed switch count in the precision replay.')
        keys = ('side_max','gap_max')
        if side['policy']=='line':
            raw = max(abs(float(side[k])-float(r[k])) for k in keys)
            err = max(abs(float(side[k])-float(high[k])) for k in keys)
            log.append(dict(study=double,case=case,**high,native_error=raw,native_rejected=int(raw>2.e-7),
                            replay_error=err))
        return {**r,**{k:high[k] for k in keys}}

    data = gather(root,tags,studies=studies,sampling=(draw,range(9301,9305)),unguarded=unguarded,
                  replay=replay,changed_codes=changed_codes)
    data['precision'] = log
    return data


def collect(root,dest,reference=HERE/'results'):
    studies = dict(CH=STUDIES['BX'],CI=STUDIES['BY'])
    data = paired_tracks(root,TAGS,studies,'CO','CL',FITTED)
    data.update(fit=[],overlap=[])
    for case,K in CASES.items():
        name = 'ks' if case.startswith('ks') else 'lorenz'
        info = dict(case=case,name=name,K=K,d=2)
        fit = strength(root/'studyCG'/case/'normal.csv',K)
        data['fit'].extend(dict(study='CG',**info,**r) for r in fit)
        stats = overlap(root/'studyCK'/case,K,name,tags=TAGS,scan=False)
        data['overlap'].extend(dict(study='CK',**info,**r) for r in stats)
    controls(data,reference)
    dest.mkdir(parents=True,exist_ok=True)
    for key,batch in data.items():
        table(dest/f'gate_direction_{key}.csv',batch)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--reference',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest,cfg.reference)
