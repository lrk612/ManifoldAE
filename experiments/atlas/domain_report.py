"""Verify the grouped validation, fixed-geometry readouts and orientation controls."""
import argparse
import math
from pathlib import Path

from report import HERE,rows,table


CURVES = ('circle','cylinder','lo')
SURFACES = ('sphere','torus','mobius','klein')
MODES = ('flat','taper','core','secant')


def jobs():
    for name in (*CURVES,*SURFACES):
        yield name,f'orthP/{name}1a4'
    for name in CURVES:
        yield name,f'wideP/{name}1l4'
    for name in ('torus','klein'):
        yield name,f'degreeP/{name}1l2'


def compare(a,b,keys,tol=1.e-6):
    for key in keys.split():
        if a[key]==b[key]:
            continue
        if not math.isclose(float(a[key]),float(b[key]),rel_tol=tol,abs_tol=tol):
            raise ValueError(f'Mismatch {key}: {a[key]} vs {b[key]}')


def collect(root,dest,reference=HERE/'results'):
    def source(key):
        return rows(reference/f'surface_{key}.csv')
    base = {r['tag']:r for r in source('models')}
    mesh = {r['tag']:r for r in source('mesh')}
    scores = {(r['tag'],r['split']):r for r in source('scores')}
    out = {k:[] for k in ('validation','scores','mesh','sign')}
    for name,tag in jobs():
        path = root/'readQ'/tag.replace('/','_')
        valid = rows(path/'validation.csv')
        if tuple(r['mode'] for r in valid)!=MODES:
            raise ValueError('Missing comparison.')
        for item in valid:
            mode = item['mode']
            folder = path/mode
            fit, = rows(folder/'fit.csv')
            if fit['tag']!=tag or fit['mode']!=mode or not float(fit['match'])<=1.e-5:
                raise ValueError('Input/frequency pairing failed.')
            if sum(int(item[k+'_n']) for k in ('inner','ring','outer'))!=int(item['n']):
                raise ValueError('Unaccounted validation row.')
            compare(item,valid[0],'n inner_n overlap_n ring_n outer_n')
            out['validation'].append(dict(name=name,**fit,**{'val_'+k:v for k,v in item.items() if k!='mode'}))
            folder = folder/'check'
            sample, = rows(folder/'sample.csv')
            if not math.isclose(float(sample['v_base']),float(base[tag]['v_after']),rel_tol=1.e-4):
                raise ValueError('Paired noise changed.')
            if mode=='flat' and name not in ('lo','cylinder'):
                compare(sample,base[tag],'soft_w1 hard_w1',1.e-5)
            for key in ('soft_w1','hard_w1'):
                if not sample[key] or not math.isfinite(float(sample[key])):
                    raise ValueError('Nonfinite generation.')
                compare(sample,base[tag],key+'_finite')
                # Report the generation drift of the unmodified control, including convolutional runs.
                if mode=='flat':
                    sample[key+'_drift'] = float(sample[key])-float(base[tag][key])
            observed = rows(folder/'scores.csv')
            if [r['split'] for r in observed]!=(['test','skipped','full'] if name=='lo' else ['test']):
                raise ValueError('Incomplete splits.')
            for r in observed:
                ref = scores[tag,r['split']]
                compare(r,ref,'n active neighbors far')
                if name in CURVES:
                    compare(r,ref,'switches U_reversals')
                if mode=='flat':
                    compare(r,ref,'hard soft U_bad')
                if not float(r['soft_check'])<=5.e-5 or (r['split']=='test' and not float(r['noisy_check'])<=5.e-5):
                    raise ValueError('Soft reconstruction mismatch.')
                out['scores'].append(dict(tag=tag,name=name,mode=mode,**r,
                                          **(sample if r['split']=='test' else {})))
            if tag in mesh:
                q, = rows(folder/'mesh.csv')
                compare(q,mesh[tag],'n sites edges overlap_sites sigma_min sigma_max')
                if mode=='flat':
                    compare(q,mesh[tag],'domain_bad soft_bad both_ok gap_max transition_c1_max')
                if int(q['soft_bad'])!=int(q['fixed_bad'])+int(q['added'])-int(q['removed']):
                    raise ValueError('Invalid Soft derivative counts.')
                out['mesh'].append(dict(tag=tag,name=name,mode=mode,**q))
    cells = {(r['tag'],r['domain'],r['expert']):r for r in source('cells')}
    for name in SURFACES:
        tag = f'orthP/{name}1a4'
        for mode in ('fit','direct'):
            for n in (96,192):
                batch = rows(root/'signQ'/name/f'{mode}{n}.csv')
                if len(batch)!=2*int(base[tag]['K']):
                    raise ValueError('Incomplete orientation check.')
                for row in batch:
                    if int(row['n'])!=n or int(row['uncertain_frame']):
                        raise ValueError('Tangent orientation uncertain.')
                    if mode=='fit' and n==96:
                        ref = cells[tag,row['domain'],row['expert']]
                        compare(row,ref,'folds contacts components pl_pass')
                    out['sign'].append(dict(tag=tag,name=name,mode=mode,**row))
    for key,records in out.items():
        table(dest/f'domain_{key}.csv',records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    cfg = p.parse_args()
    collect(cfg.root,HERE/'results')
