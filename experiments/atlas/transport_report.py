"""Reconcile the one-step inverse, transport fits and independent curve checks."""
import argparse
import math
from pathlib import Path

from domain_report import CURVES,SURFACES,compare
from probe_report import one
from report import HERE,rows,table


STUDIES = {'AA':('plain0','plain1','plain2','guard0','guard1','guard2'),
           'AC':('guard','1','32','1024')}
MODES = ('plain0','guard0','guard1')


def finite(row,keys):
    if not all(math.isfinite(float(row[k])) for k in keys.split()):
        raise ValueError('Nonfinite metrics.')


def sampling(sample,name,seed,previous):
    if sample['name']!=name or int(sample['seed'])!=seed:
        raise ValueError('Model mismatch.')
    n = 192 if name in ('lo','cylinder') else 5000
    if any(int(sample[k+'_w1_finite'])!=n for k in ('soft','hard')):
        raise ValueError('Incomplete sampler output.')
    finite(sample,'soft_w1 hard_w1 v_before v_after')
    compare(sample,{'v_before':previous['v_after']},'v_before')


def reconstruction(row,previous):
    compare(row,previous,'split n active neighbors far')
    finite(row,'hard soft hard_max U_max')
    # Only test includes an independent noisy batch.
    checks = ('soft_check','noisy_check') if row['split']=='test' else ('soft_check',)
    if not all(0<=float(row[k])<=5.e-5 for k in checks):
        raise ValueError('Explicit Soft mismatch.')


def geometry(mesh):
    return {'mesh_'+k:v for k,v in mesh.items()}


def surfaces(root,ref):
    def selected(file,mode,steps=None):
        return {(r['name'],int(r['seed'])):r for r in rows(ref/(file+'.csv'))
                if r['mode']==mode and (steps is None or int(r['steps'])==steps)}
    base = selected('probe_scores','bound')
    old = selected('overlap_ablation','wide_jet')
    test = selected('overlap_test','wide_jet')
    returned = selected('overlap_return','wide',1)
    steps,fits = [],[]
    for name in SURFACES:
        for seed in (1,2,3):
            key = name,seed
            folder = f'{name}{seed}'
            score,sample,mesh = (one(root/'studyZ'/folder,k) for k in ('scores','sample','mesh'))
            sampling(sample,name,seed,base[key])
            reconstruction(score,test[key])
            compare(score,returned[key],'hard soft')
            compare(mesh,{'outside':returned[key]['lost']},'outside')
            compare(mesh,old[key],'ordered_pairs ordered_triples')
            compare(geometry(mesh),test[key],'mesh_n mesh_samples mesh_edges mesh_active mesh_sites '
                    'mesh_overlap_sites mesh_sigma_min mesh_sigma_max mesh_triple_groups mesh_triple_points')
            finite(mesh,'triple_c1_max roundtrip_max domain_max soft_max max_secant')
            if not float(mesh['match'])<=1.e-10 or not float(mesh['jvp_check'])<=1.e-8:
                raise ValueError('Endpoint or Soft differential mismatch.')
            steps.append(dict(mode='wide',steps=1,**sample,**score,**geometry(mesh)))

            controls = {}
            for study,modes in STUDIES.items():
                batch = rows(root/('study'+study)/folder/'test.csv')
                if tuple(q['mode'] for q in batch)!=modes:
                    raise ValueError(f'Incomplete controls for {folder} in {study}.')
                for q in batch:
                    if (q['name'],int(q['seed']))!=key or int(q['training'])<=0:
                        raise ValueError('Unexpected training set.')
                    finite(q,'norm v_after hard soft maximum triple_c1_max roundtrip_max')
                    compare(q,sample,'v_before')
                    compare(q,old[key],'ordered_pairs ordered_triples pairs near')
                    compare(q,batch[0],'training')
                    if q['lost']!=q['outside'] or int(q['lost'])!=sum(
                            int(q[k]) for k in ('tangent_only','normal_only','either','neither')):
                        raise ValueError('Inconsistent loss of support.')
                    controls[q['mode']] = q
                    fits.append(dict(study=study,**q))
            compare(controls['plain0'],old[key],'norm hard soft outside triple_c1_max roundtrip_max',1.e-8)
            compare(controls['plain0'],test[key],'v_after')
            compare(controls['guard'],controls['guard0'],
                    'training norm hard soft outside triple_c1_max roundtrip_max v_after',1.e-8)
    return steps,fits


def curves(root,ref):
    def source(file,*keys):
        return {tuple(r[k] for k in ('tag',*keys)):r for r in rows(ref/f'surface_{file}.csv')}
    model,route = source('models'),source('routing')
    previous,cells = source('scores','split'),source('curves','expert')
    scores,domains = [],[]
    for name in CURVES:
        for seed in ((1,2,3) if name=='lo' else (1,)):
            folder = f'{name}{seed}'
            tag = f'wideP/{folder}l4'
            splits = ('test','skipped','full') if name=='lo' else ('test',)
            for mode in MODES:
                path = root/'studyAB'/folder/mode
                # The remaining LO variants may be in an independent run directory.
                if not (path/'sample.csv').is_file():
                    path = root/'studyABrest'/folder/mode
                sample,mesh = (one(path,k) for k in ('sample','mesh'))
                sampling(sample,name,seed,model[tag,])
                compare(sample,model[tag,],'training')
                if mode=='plain0':
                    control = sample
                compare(sample,control,'training_pairs')
                if sample['mode']!=mode or mesh['part']!=splits[-1]:
                    raise ValueError('Unexpected curve fit or trajectory.')
                compare(mesh,route[tag,],'soft_n overlap_n')
                if int(mesh['ordered_pairs'])!=2*int(mesh['overlap_n']) or int(mesh['ordered_triples']):
                    raise ValueError('Invalid two-chart support.')
                finite(mesh,'roundtrip_max soft_dmax transition_min')
                detail = rows(path/'domain.csv')
                if [r['expert'] for r in detail]!=['0','1']:
                    raise ValueError('Missing scalar chart.')
                for r in detail:
                    compare(r,cells[tag,r['expert']],'n pairs derivative_min derivative_max sign_minority')
                    domains.append(dict(name=name,seed=seed,mode=mode,part=mesh['part'],**r))
                batch = rows(path/'scores.csv')
                if tuple(r['split'] for r in batch)!=splits:
                    raise ValueError('Incomplete reconstruction splits.')
                for r in batch:
                    baseline = previous[tag,r['split']]
                    reconstruction(r,baseline)
                    compare(r,baseline,'switches U_reversals')
                    info = dict(name=name,seed=seed,mode=mode,tag=tag)
                    if r['split']=='test':
                        info.update(sample)
                    if r['split']==mesh['part']:
                        info.update(geometry(mesh))
                    scores.append(dict(**info,**r))
    return scores,domains


def collect(root,dest,reference=HERE/'results'):
    steps,fits = surfaces(root,reference)
    scores,domains = curves(root,reference)
    dest.mkdir(exist_ok=True,parents=True)
    for key,batch in [('step',steps),('fit',fits),('curve',scores),('domain',domains)]:
        table(dest/f'transport_{key}.csv',batch)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
