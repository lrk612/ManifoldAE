"""Assemble the paired encoder comparison. Reject incomplete or unpaired cells."""
import argparse
import math
from pathlib import Path

from report import NAMES, rows, table

SEEDS = (11,17,23)
DRAWS = (20261129,9571,9572)
MODES = ('clean','diffusion')
PROBES = ('transfer','reset','unaligned')


def check(ok,context):
    if not ok:
        raise ValueError(f'Incomplete or mismatched experiment: {context}')


def exactly(records,field,expected,context):
    keys = [r[field] for r in records]
    check(sorted(keys)==sorted(expected),context)


def take(path,**identity):
    batch = rows(path)
    check(batch and all(all(r[k]==str(v) for k,v in identity.items()) for r in batch),path)
    for r in batch:
        for v in r.values():
            check(v is not None and v.lower() not in ('nan','inf','-inf'),path)
    return batch


def shared(batch,keys,context):
    for key in keys:
        check(len({r[key] for r in batch})==1,(context,key))


def atlas(src,name,seed,features,geometry,normal,noise):
    metadata = []
    held = seed==29
    sources = ['originH2','originHD2'] if held else ['originP2','originD2']
    audits = ['originHA','originHDA'] if held else ['originAudit','originDelta']
    common = dict(name=name,seed=seed,data_seed=31 if held else 1)
    for mode in MODES:
        suffix = Path(mode)/f's{seed}'
        for audit,model,label in zip(audits,sources,('original','distilled')):
            probes = ('transfer',) if held or label=='distilled' else PROBES
            folder = src/audit/suffix
            match = dict(**common,mode=mode)
            feat, = take(folder/f'{name}_features.csv',**match,steps=100000,batch=256,
                         points=1024,pairs=523776)
            features.append(dict(stage=label,**feat))
            tested = take(folder/f'{name}.csv',**match,grid=96,mesh_points=9216,scan_points=65536)
            exactly(tested,'probe',probes,folder)
            for r in tested:
                k = 4 if name=='circle' else 8
                p = src/model/r['probe']/suffix/f'{name}.csv'
                meta, = take(p,**match,probe=r['probe'],K=k,updates=6000,chart_batch=160)
                check(all(feat[key]==v for key,v in meta.items() if key in feat),p)
                check(int(r['allocated'])==k,p)
                check(0<=int(r['U_double_ok_points'])<=int(r['U_overlap_points'])<=9216,p)
                check(int(r['U_double_ok_points'])<=int(r['U_covered_points'])<=9216,p)
                for domain in ('A','U'):
                    check(int(r[domain+'_overlap_pairs'])<=int(r[domain+'_pair_opportunities']),p)
                check((int(r['seam_edges'])>0)==bool(r['seam_gap_max']),p)
                metadata.append(dict(stage=label,**meta))
                geometry.append(dict(stage=label,**r))
        pert = take(src/('originHeld' if held else 'originDelta')/suffix/f'{name}_probe.csv',name=name,seed=seed,mode=mode,
                    inputs=4096,probes=16384 if name=='klein' else 8192,amount=.02)
        exactly(pert,'source',sources,name)
        normal.extend(pert)
        tests = take(src/('originHeld' if held else 'originNoise')/suffix/f'{name}.csv',name=name,seed=seed,mode=mode,n=4096)
        for source in sources:
            draws = [r for r in tests if r['source']==source]
            exactly(draws,'draw',['9911','9912','9913'],name)
        check(len(tests)==6,name)
        noise.extend(tests)
    shared(metadata,('observations','initial','rng','steps','batch'),common)
    if not held:
        shared([r for r in metadata if r['probe']!='transfer'],['decoder'],common)
    for mode in MODES:
        shared([r for r in metadata if r['mode']==mode and r['probe']=='transfer'],['decoder'],common)
    changed = [r for r in metadata if r['stage']=='distilled']
    shared(changed,('direction_rng','direction_steps','weight','sigma','direction_batch'),common)
    check([changed[0][k] for k in ('direction_steps','weight','sigma','direction_batch')]
          ==['6000','0.1','0.01','192'],common)
    return metadata


def sampling(src,name):
    records = []
    phases = [('phase1','global'),('raw','soft'),('raw','hard'),
              ('calibrated','soft'),('calibrated','hard')]
    for tag,stage,seeds in [('originGen','reference',[1]),('originGen','original',SEEDS),
                            ('originDGen','distilled',SEEDS)]:
        for seed in seeds:
            path = src/tag/f's{seed}'/f'{name}.csv'
            values = take(path,system=name,seed=seed,steps=100,n=5000)
            expected = [('v7','soft'),('v7','hard')] if seed==1 else phases
            keys = [(r['model'],r['mode'],int(r['draw'])) for r in values]
            check(sorted(keys)==sorted((k,m,z) for k,m in expected for z in DRAWS),path)
            shared([r for r in values if r['model']!='phase1'],['switch'],path)
            check(all(math.isfinite(float(r['w1'])) and float(r['w1'])>0 for r in values),path)
            records.extend(dict(stage=stage,**r) for r in values)
    for draw in DRAWS:
        shared([r for r in records if int(r['draw'])==draw],['initial'],(name,draw))
    return records


def switched(src,name,records,aligned=False):
    values = []
    for seed in SEEDS:
        path = src/('originStrong' if aligned else 'originSwitch')/f's{seed}'/f'{name}.csv'
        batch = take(path,system=name,seed=seed,steps=100,n=5000)
        reference = [r for r in records if int(r['seed'])==seed and r['model']=='calibrated']
        def key(r):
            return (r['stage'],r['mode'],r['draw'],r['initial'],None if aligned else r['switch'])
        check(sorted(map(key,batch))==sorted(map(key,reference)),path)
        check(all(float(r['soft_delta'])<1e-5 and float(r['w1'])>0 for r in batch),path)
        shared(batch,['parameters'],path)
        if aligned:
            for arm in ('original','distilled'):
                shared([r for r in batch if r['stage']==arm],['switch'],path)
        values.extend(batch)
    return values


def alignment(src,name,seed,metadata,mode='diffusion'):
    tag = 'originAlign' if mode=='diffusion' else 'originClean'
    folder = src/tag/f's{seed}'
    common = dict(name=name,seed=seed,data_seed=31 if seed==29 else 1)
    geo = take(folder/f'{name}.csv',**common,grid=96,mesh_points=9216,scan_points=65536)
    noise = take(folder/f'{name}_noise.csv',**common,n=4096)
    arms = ['original','distilled','reset'] if mode=='diffusion' else ['original','distilled']
    exactly(geo,'arm',arms,folder)
    check(len(noise)==3*len(arms),folder)
    for r in geo:
        arm,probe = r['arm'],r['probe']
        check(probe==('reset' if arm=='reset' else 'transfer'),folder)
        check(float(r['align'])==(.05 if arm=='reset' else .5),folder)
        matched = [v for v in noise if v['arm']==arm]
        exactly(matched,'draw',['9911','9912','9913'],folder)
        path = src/tag/arm/probe/mode/f's{seed}'/f'{name}.csv'
        row, = take(path,**common,mode=mode,K=r['allocated'],probe=probe,updates=6000)
        reference = [v for v in metadata if v['mode']==mode and v['probe']=='transfer'
                     and v['stage']==('original' if arm=='original' else 'distilled')]
        shared(reference+[row],['initial','observations','rng','chart_batch'],path)
        if arm!='original':
            shared(reference+[row],['direction_rng'],path)
        if arm!='reset':
            shared(reference+[row],['decoder'],path)
        elif seed!=29:
            shared([v for v in metadata if v['probe']=='reset']+[row],['decoder'],path)
    return geo,noise


def witnesses(src):
    points = []
    for name,seed in [('torus',17),('klein',23)]:
        group = take(src/'originWitness'/f'{name}.csv',name=name,seed=seed,grid=192)
        check(len(group)==4 and min(float(r['margin']) for r in group)>.05,name)
        shared(group,['expert','x_distance'],name)
        for i in ('0','1'):
            pair = [r for r in group if r['point']==i]
            exactly(pair,'model',['original','strong'],name)
            shared(pair,['u','v'],name)
        for arm in ('original','strong'):
            a,b = [r for r in group if r['model']==arm]
            dist = math.hypot(float(a['z1'])-float(b['z1']),float(a['z2'])-float(b['z2']))
            check(math.isclose(dist,float(a['z_distance']),abs_tol=1e-12),name)
            if arm=='original':
                check(float(a['x_distance'])>.25 and dist<1e-10,name)
        points.extend(group)
    return points


def graph_check(src):
    folder = src/'originGraph'
    decisions,charts,noise = [],[],[]
    for name in NAMES:
        for data_seed in (1,31):
            r, = take(folder/f'{name}_{data_seed}.csv',name=name,data_seed=data_seed)
            d = 1 if name=='circle' else 2
            widen = int(r['small'])>=d+1 and int(r['shared'])<d+1
            check(int(r['k'])==(120 if widen else 40),r)
            decisions.append(r)
            if not widen:
                continue
            for seed in ([29] if data_seed==31 else SEEDS):
                for mode in MODES:
                    for stage in ('original','distilled'):
                        base = f'{name}_{seed}_{mode}_{stage}'
                        fields = dict(name=name,seed=seed,data_seed=data_seed,mode=mode,
                                      stage=stage,align=.5,graph=120,pair_nn=40)
                        fit = src/'originGraphFit'
                        row, = take(fit/f'{base}.csv',**fields,grid=96,mesh_points=9216)
                        batch = take(fit/f'{base}_noise.csv',**fields,n=4096)
                        exactly(batch,'draw',['9911','9912','9913'],base)
                        charts.append(row)
                        noise.extend(batch)
    return decisions,charts,noise


def collect(src,dest):
    features,geometry,normal,noise,generated,refs,metadata = [],[],[],[],[],[],[]
    split,strong,trace,aligned,perturbed = [],[],[],[],[]
    for name in NAMES:
        for seed in (*SEEDS,29):
            meta = atlas(src,name,seed,features,geometry,normal,noise)
            metadata.extend(meta)
            for mode in MODES:
                geo,probe = alignment(src,name,seed,meta,mode)
                aligned.extend(dict(mode=mode,**r) for r in geo)
                perturbed.extend(dict(mode=mode,**r) for r in probe)
        records = sampling(src,name)
        generated.extend(records)
        split.extend(switched(src,name,records))
        strong.extend(switched(src,name,records,True))
        for seed in SEEDS:
            points = take(src/'originTrace'/f's{seed}'/f'{name}.csv',system=name,seed=seed,n=5000)
            def token(r):
                return (r['stage'],r['draw'],r['initial'])
            ref = [r for r in records if r['model']=='phase1' and int(r['seed'])==seed]
            check(sorted(map(token,points))==sorted(map(token,ref)),(name,seed))
            trace.extend(points)
        ref, = take(src/'originGen'/'s1'/f'{name}_reconstruction.csv',name=name)
        refs.append(ref)
    graphs,adapted,adapted_noise = graph_check(src)
    dest.mkdir(exist_ok=True,parents=True)
    for label,data in [('features',features),('geometry',geometry),('normal',normal),
                       ('noise',noise),('generation',generated),('switch',split),
                       ('strong',strong),
                       ('trace',trace),('v7',refs),('training',metadata),
                       ('align',aligned),('align_noise',perturbed),('witness',witnesses(src)),
                       ('graphs',graphs),('adapted',adapted),('adapted_noise',adapted_noise)]:
        table(dest/f'origin_{label}.csv',data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('out'))
    p.add_argument('--dest',type=Path,default=Path('results'))
    args = p.parse_args()
    collect(args.source,args.dest)
