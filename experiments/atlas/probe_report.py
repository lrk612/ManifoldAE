"""Pair three independent fits at constant observation seed on the four surfaces."""
import argparse
from pathlib import Path
import math

from report import HERE,rows,table
from domain_report import SURFACES,compare


def one(folder,key):
    item, = rows(folder/f'{key}.csv')
    return item


def sources(name,seed,rs,tu,vw):
    run = f'{name}{seed}'
    parent = tu/'checkT'/run
    a,b = (rs/'orientR'/name,rs/'ringS'/name) if seed==1 else (parent,parent)
    return {'base':a/'0','ring':b/'0.35','span':tu/'spanU'/(name if seed==1 else run)/'0.35',
            'weak':vw/'ridgeW'/run/'0.35','strong':vw/'ridgeV'/run/'0.35',
            'bound':vw/'boundX'/run}


def collect(rs,tu,vw,dest):
    results,noise,charts,fits,overlaps = [],[],[],[],[]
    for name in SURFACES:
        K = dict(sphere=4,mobius=16,torus=8,klein=8)[name]
        for seed in (1,2,3):
            paths = sources(name,seed,rs,tu,vw)
            ref = one(paths['base'],'mesh')
            baseline = one(paths['ring'],'scores')
            changes = rows(paths['bound']/'compatibility.csv')
            if [r['mode'] for r in changes]!=['base','ring','bound']:
                raise ValueError('Missing overlap ablation.')
            for r in changes:
                if r['name']!=name or int(r['seed'])!=seed or int(r['active'])!=K:
                    raise ValueError('Unexpected model for chart overlap.')
                compare(r,changes[0],'samples triple_groups triple_points ordered_pairs ordered_triples')
                if bool(int(r['ordered_triples']))!=bool(r['triple_c1_max']):
                    raise ValueError('Missing or undefined triple derivative.')
            overlaps.extend(changes)
            for mode,folder in paths.items():
                meta = dict(name=name,seed=seed,mode=mode)
                score = one(folder,'scores')
                sample = one(folder,'sample')
                if int(score['active'])!=K or int(score['n'])!=96**2:
                    raise ValueError('Wrong routing coverage.')
                if any(int(sample[key+'_finite'])!=5000 or not math.isfinite(float(sample[key]))
                       for key in ('soft_w1','hard_w1')):
                    raise ValueError('Incomplete sample.')
                if max(float(score['soft_check']),float(score['noisy_check']))>5.e-5:
                    raise ValueError('Soft prediction failed.')
                if mode=='bound':
                    if not math.isclose(float(sample['v_raw']),float(one(paths['ring'],'sample')['v_after']),
                                        rel_tol=1.e-5):
                        raise ValueError('Unpaired noisy observations.')
                    sample['v_after'] = sample.pop('v')
                elif mode!='span':
                    compare(sample,score,'noisy_check')
                row = dict(**meta,**score)
                row.update(sample)
                if mode=='span':
                    bands = rows(folder/'noise.csv')
                    if len(bands)!=7 or float(sample['clean_change'])>1.e-5:
                        raise ValueError('Span control changed the clean features.')
                    compare(score,baseline,'hard soft',1.e-6)
                    noise.extend(dict(**meta,**r) for r in bands)
                else:
                    mesh = one(folder,'mesh')
                    compare(mesh,ref,'n sites edges overlap_sites')
                    if mode!='bound' and abs(float(sample['restored'])-float(score['hard']))>1.e-6:
                        raise ValueError('Reconstruction changed on reload.')
                    row.update({'mesh_'+k:v for k,v in mesh.items()})
                    cells = rows(folder/'sign.csv')
                    for kind in ('A','U'):
                        batch = [q for q in cells if q['domain']==kind]
                        if sorted(int(q['expert']) for q in batch)!=list(range(K)):
                            raise ValueError('Incomplete coverage.')
                        if any(int(q['n'])!=192 or int(q['uncertain_frame']) for q in batch):
                            raise ValueError('Check the mesh resolution and frames.')
                        for key in ('pl_pass','folds','reverse','contacts'):
                            row[kind+'_'+key] = sum(int(q[key]) for q in batch)
                        row[kind+'_min'] = min(float(q['smallest']) for q in batch)
                    charts.extend(dict(**meta,**r) for r in cells)
                    if mode=='bound':
                        detailed = rows(folder/'sign384.csv')
                        for kind in ('A','U'):
                            batch = [q for q in detailed if q['domain']==kind]
                            if sorted(int(q['expert']) for q in batch)!=list(range(K)):
                                raise ValueError('Missing refined chart.')
                            if any(int(q['n'])!=384 or int(q['uncertain_frame']) for q in batch):
                                raise ValueError('Refined orientation could not be checked.')
                            for key in ('pl_pass','folds','reverse','contacts'):
                                row[kind+'384_'+key] = sum(int(q[key]) for q in batch)
                            row[kind+'384_min'] = min(float(q['smallest']) for q in batch)
                        charts.extend(dict(**meta,**r) for r in detailed)
                    if mode not in ('base','bound'):
                        items = rows(folder/'fit.csv')
                        if len(items)!=K:
                            raise ValueError('Missing support constraints.')
                        fits.extend(dict(**meta,**r) for r in items)
                        for k in ('before','after','conflicts'):
                            row['probe_'+k] = sum(int(q[k]) for q in items)
                        if mode=='ring':
                            row['weight_change'] = one(paths['span'],'sample')['change']
                        else:
                            row['weight_change'] = math.sqrt(sum(float(q['norm'])**2 for q in items))
                results.append(row)
    for key,records in [('scores',results),('noise',noise),('cells',charts),('constraints',fits),
                        ('overlap',overlaps)]:
        table(dest/f'probe_{key}.csv',records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rs',type=Path,default=HERE/'out')
    p.add_argument('--tu',type=Path,default=HERE/'out')
    p.add_argument('--vw',type=Path,default=HERE/'out')
    cfg = p.parse_args()
    collect(cfg.rs,cfg.tu,cfg.vw,HERE/'results')
