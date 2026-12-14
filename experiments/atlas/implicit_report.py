"""Pair the implicit inverse audits without pooling grids or fallback steps."""
import argparse
import math
from pathlib import Path

from domain_report import SURFACES,compare
from probe_report import one
from report import HERE,NAMES,rows,table
from transport_report import geometry,reconstruction,sampling


def numeric(q):
    for k,v in q.items():
        if k in ('name','split') or v=='':
            continue
        if not math.isfinite(float(v)) or (k!='minimum' and float(v)<0):
            raise ValueError(f'Invalid {k}={v}')


def screen(q):
    numeric(q)
    rank,d,degree,count = (int(q[k]) for k in ('rank','d','degree','equations'))
    if not 0<rank<=int(q['n']):
        raise ValueError('Invalid training rank.')
    if not degree:
        if count:
            raise ValueError('Equations reported without a selected constraint.')
        return 0
    terms = math.comb(rank+degree,degree)
    if not (2<=degree<=6 and 0<rank-d<=count<=terms<=min(512,int(q['n'])//5)
            and .001<=float(q['rank_ratio'])<=1 and float(q['leakage'])<=.001
            and float(q['train_move'])<=1.e-5 and float(q['residual'])>=0):
        raise ValueError('Failed constraint criteria.')
    return 1


def fits(paths,name,seed,out):
    selected = {}
    fractions = {'AD':0.,'AE':.1,'AG':.1,'AH':.1}
    for study,fraction in fractions.items():
        fit = one(paths[study],'constraint')
        selected[study] = screen(fit)
        if int(fit['n'])!=5000 or int(fit['d'])!=2 or float(fit.get('fraction',fraction))!=fraction:
            raise ValueError('Unexpected training size, dimension or radius.')
        if study=='AD':
            base = fit
        elif study=='AH':
            compare(fit,base,'rank n d')
            if not selected[study] or float(fit['floor'])<=1.e-12:
                raise ValueError('Missing damped fit.')
        else:
            compare(fit,base,' '.join(base),1.e-12)
        # Earlier undamped files did not record the floor or radius.
        row = dict(study=study,name=name,seed=seed,selected=selected[study],
                   damping=.02 if study=='AH' else 0.,fraction=fraction)
        row.update(fit)
        out.append(row)
    return selected


def read(path,name,seed,columns,expected):
    batch = rows(path)
    if [tuple(float(r[k]) for k in columns.split()) for r in batch]!=expected:
        raise ValueError(f'Incomplete comparison in {path}')
    for r in batch:
        if (r['name'],int(r['seed']))!=(name,seed) or '' in r.values():
            raise ValueError(f'Incomplete row or model mismatch in {path}')
        numeric(r)
    return batch


def differential(q,ref):
    compare(q,ref,'mesh_n mesh_directions mesh_sites mesh_sigma_min mesh_sigma_max mesh_smallest_ratio')
    if float(q['mesh_jvp_check'])>1.e-8:
        raise ValueError('Soft differential mismatch.')
    for kind,total in [('soft','n'),('domain','sites')]:
        key = 'mesh_'+kind
        bad = int(q[key+'_bad'])
        top = float(q[key+'_max'])
        if bad>int(q['mesh_'+total]) or bool(bad)!=(top>=1.) or float(q[key+'_p95'])>top:
            raise ValueError('Inconsistent derivative statistics.')
    if int(q['mesh_soft_bad'])!=int(q['mesh_fixed_bad'])+int(q['mesh_added'])-int(q['mesh_removed']):
        raise ValueError('Inconsistent routing counts.')


def grid(q):
    n,pairs,outside = (int(q[k]) for k in ('n','ordered_pairs','outside'))
    if (n!=int(q['grid'])**2 or pairs<=0 or pairs%2 or outside>pairs or float(q['worst'])<0
            or (float(q['minimum'])<=0)!=bool(outside) or float(q['minimum'])>.5):
        raise ValueError('Invalid directed grid counts or margin.')


def collect(root,dest):
    ref = HERE/'results'
    controls = {(r['name'],int(r['seed'])):r for r in rows(ref/'transport_step.csv')}
    guards = {(r['name'],int(r['seed'])):r for r in rows(ref/'transport_fit.csv')
              if r['study']=='AA' and r['mode']=='guard0'}
    result = {k:[] for k in ('constraint','position','sample','grid','guard')}
    for name in SURFACES:
        for seed in (1,2,3):
            baseline,guard = controls[name,seed],guards[name,seed]
            paths = {s:root/('study'+s)/f'{name}{seed}' for s in ('AD','AE','AF','AG','AH')}
            use = fits(paths,name,seed,result['constraint'])
            positions = {}
            for study,fraction in [('AD',0.),('AE',.1)]:
                batch = read(paths[study]/'position.csv',name,seed,'steps',[(j,) for j in (0,1,3,7)])
                for q in batch:
                    j = int(q['steps'])
                    compare(q,guard,'pairs near')
                    lost = int(q['lost'])
                    if (int(q['actual'])!=j*use[study] or lost>int(q['pairs'])
                            or int(q['near_lost'])>min(lost,int(q['near']))
                            or lost!=sum(int(q[k]) for k in ('tangent_only','normal_only','either','neither'))):
                        raise ValueError('Inconsistent inverse or loss of support.')
                    if (not j and study=='AE') or (not use[study] and j):
                        compare(q,positions[0],' '.join(k for k in q if k!='steps'),1.e-10)
                    positions[j] = q
                    result['position'].append(dict(study=study,fraction=fraction,**q))

            sample,score,mesh = (one(paths['AF'],k) for k in ('sample','scores','mesh'))
            for r in (sample,score,mesh):
                numeric(r)
                if '' in r.values():
                    raise ValueError('Incomplete sampling audit.')
            sampling(sample,name,seed,{'v_after':baseline['v_before']})
            reconstruction(score,baseline)
            compare(score,positions[3],'hard soft',1.e-5)  # float32 endpoint vs float64 check
            compare(mesh,{'outside':positions[3]['lost']},'outside')
            if float(mesh['match'])>1.e-10:
                raise ValueError('Endpoint mismatch.')
            geo = geometry(mesh)
            differential(geo,baseline)
            compare(geo,baseline,'mesh_active mesh_edges mesh_samples mesh_overlap_sites mesh_triple_groups '
                    'mesh_triple_points mesh_ordered_pairs mesh_ordered_triples')
            result['sample'].append(dict(study='AF',fraction=.1,steps=3,actual=3*use['AE'],**sample,**score,**geo))

            sizes = [(n,j) for n in (96,192,384) for j in (3,7)]
            for q in read(paths['AG']/'grid.csv',name,seed,'grid steps',sizes):
                n,j = int(q['grid']),int(q['steps'])
                grid(q)
                if int(q['actual'])!=j*use['AG']:
                    raise ValueError('Unexpected grid iteration count.')
                if n==96:
                    compare(q,dict(ordered_pairs=positions[j]['pairs'],outside=positions[j]['lost']),
                            'ordered_pairs outside')
                if j==3:
                    paired = q
                else:
                    compare(q,paired,'ordered_pairs n')
                    if not use['AG']:
                        compare(q,paired,'outside minimum worst')
                result['grid'].append(dict(study='AG',fraction=.1,**q))

            for q in read(paths['AH']/'test.csv',name,seed,'scale',[(1.,),(.5,)]):
                q = dict(study='AH',grid=384,fraction=.1,steps=7,actual=7*use['AH'],**q)
                grid(q)
                compare(q,paired,'n ordered_pairs')
                differential(q,baseline)
                compare(q,{'mesh_overlap':baseline['mesh_overlap_sites']},'mesh_overlap')
                result['guard'].append(q)
    for key,batch in result.items():
        if key!='constraint' and any(r.keys()!=batch[0].keys() for r in batch):
            raise ValueError(f'Inconsistent {key} columns.')
    dest.mkdir(exist_ok=True,parents=True)
    for key,batch in result.items():
        table(dest/f'implicit_{key}.csv',batch)


def scope(root,dest):
    dims = {r['name']:(int(r['d']),int(r['samples'])) for r in rows(HERE/'results/applicability.csv')}
    path = root/'studyAI'
    if len(dims)!=21 or {p.stem for p in path.glob('*.csv')}!=set(dims):
        raise ValueError('Expected one screen for each of the 21 systems.')
    result = []
    for name,(d,n) in sorted(dims.items()):
        levels = [0.,.0001,.01] if name in NAMES else [0.]
        batch = rows(path/f'{name}.csv')
        if [float(r['noise']) for r in batch]!=levels:
            raise ValueError(f'Unexpected noise levels for {name}.')
        for r in batch:
            width = int(r['width'])
            compare(r,batch[0],'width truncated')
            if (r['name']!=name or int(r['d'])!=d or int(r['n'])!=n
                    or int(r['truncated'])!=int(width>512) or not 0<int(r['rank'])<=(32 if width>512 else width)
                    or name=='fhn_stable' and width!=2*128*128
                    or int(r['selected'])!=screen(r) or int(r['selected']) and float(r['floor'])<=1.e-12):
                raise ValueError(f'Invalid training-only screen for {name}.')
            result.append(dict(study='AI',damping=.02,**r))
    dest.mkdir(exist_ok=True,parents=True)
    table(dest/'implicit_scope.csv',result)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--scope',action='store_true',help='Collect studyAI only.')
    cfg = p.parse_args()
    (scope if cfg.scope else collect)(cfg.root,cfg.dest)
