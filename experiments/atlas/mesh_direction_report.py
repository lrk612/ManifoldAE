"""Pair directional decoder fits and observed-state updates on the same meshes."""
import argparse
import math
from pathlib import Path

from domain_report import compare
from report import HERE,rows,table
from step_report import check_score


EXPERTS = dict(circle=2,sphere=4,torus=8,mobius=16,klein=8)
AZ = ('code_cov','noise_cov','normal_cov','along_cov','preserve_cov','matched_cov')
BC = ('raw_step','raw_safe')
DOMAIN = 'K d n directions support sites overlap ordered_pairs ordered_triples test_pairs'
FIXED = 'sigma_min sigma_max smallest_ratio near_zero test_flat'
COUNTS = set((DOMAIN+' seed errors test_bad test_flat train_bad cross_bad soft_bad fixed_bad '
              'added removed domain_bad near_zero outside singular expert expanded centers switches weak').split())
METRICS = set((DOMAIN+' '+FIXED+' name seed tag soft_check noisy_check hard soft errors worst '
               'tangent_rms normal_rms normal_max test_bad train_bad cross_bad jvp_check soft_bad '
               'soft_max soft_p95 routing_max fixed_bad added removed domain_bad domain_max domain_p95 '
               'outside singular transition_min transition_max roundtrip_max roundtrip_p95 '
               'triple_c1_max triple_c1_p95').split())
FIT = {'AZ':'tag expert n expanded centers switches alpha before after explained p05 normal_fraction weak',
       'BC':'expert n alpha full_max full_rho selected_max selected_rho variance radius'}


def read(path,fields):
    data = rows(path)
    for r in data:
        if r.keys()!=fields or None in r.values():
            raise ValueError(f'Malformed row in {path}')
        for k,v in r.items():
            if k in ('name','tag'):
                continue
            if k.startswith('triple_c1_') and r['ordered_triples']=='0':
                if v:
                    raise ValueError(f'Unexpected triple statistics in {path}')
                continue
            if k in ('normal_fraction','weak') and r['tag'] in AZ[:2] and not v:
                continue
            value = int(v) if k in COUNTS else float(v)
            if not math.isfinite(value) or value<0:
                raise ValueError(f'Invalid {k}={v} in {path}')
    return data


def check_mesh(r,base,study):
    check_score(r)
    compare(r,base,DOMAIN)
    if study=='AZ':
        compare(r,base,FIXED,1.e-9)
    n,K,d,sites,overlap,pairs,triples = (int(r[k]) for k in
        ('n','K','d','sites','overlap','ordered_pairs','ordered_triples'))
    # These meshes contain only single, double and triple memberships.
    if (n!=4096 or int(r['directions'])!=d or sites!=int(r['support'])
            or not 0<overlap<=n or triples%6 or triples//6>overlap or (K==2 and triples)
            or sites!=n+overlap+triples//6 or pairs!=2*overlap+4*(triples//6)):
        raise ValueError('Inconsistent mesh or overlap counts.')
    test = int(r['test_pairs'])
    if (not 0<test<=sites*(n-1)//2 or max(int(r['test_bad']),int(r['test_flat']))>test
            or int(r['cross_bad'])>5000*sites or max(int(r['singular']),int(r['outside']))>pairs
            or int(r['errors'])>sites or bool(int(r['errors']))!=(float(r['worst'])>.05)
            or int(r['near_zero'])>sites or int(r['removed'])>int(r['fixed_bad'])
            or int(r['added'])+int(r['fixed_bad'])>n):
        raise ValueError('Invalid error denominator.')
    if r['tag']!='raw_step' and int(r['train_bad']):
        raise ValueError('Screened model failed training secants.')
    for key,total in [('soft',n),('domain',sites)]:
        bad = int(r[key+'_bad'])
        if bad>total or bool(bad)!=(float(r[key+'_max'])>=1):
            raise ValueError('Inconsistent differential failures.')
    for key in ('domain','soft','roundtrip',*(['triple_c1'] if triples else [])):
        if float(r[key+'_p95'])>float(r[key+'_max']):
            raise ValueError('Quantile exceeds maximum.')
    normal = float(r['normal_rms'])
    if (normal>float(r['normal_max']) or float(r['smallest_ratio'])>1.+1.e-10
            or float(r['sigma_min'])>float(r['sigma_max'])
            or float(r['transition_min'])>float(r['transition_max'])):
        raise ValueError('Invalid differential extrema.')
    if study=='BC':
        lower,exact,defect = (float(r[k]) for k in ('lower_rms','exact_rms','domain_max'))
        if (lower>min(exact,normal)+1.e-8 or lower+1.e-8<(1.-defect)*exact
                or normal>(1.+defect)*exact+1.e-8):
            raise ValueError('Invalid normal response bound.')


def check_fit(az,bc):
    clean,noisy,normal = (az[tag] for tag in AZ[:3])
    n,alpha = int(bc['n']),float(bc['alpha'])
    if (not 0<n<=5000 or min(float(bc[k]) for k in ('variance','radius'))<=0
            or alpha not in {0.,*(2.**-i for i in range(11))}
            or float(bc['selected_max'])>.05 or float(bc['selected_rho'])>=1.
            or (alpha==1.)!=(float(bc['full_max'])<=.05 and float(bc['full_rho'])<1.)):
        raise ValueError('Invalid observed step selection.')
    if alpha==1.:
        compare(bc,dict(selected_max=bc['full_max'],selected_rho=bc['full_rho']),
                'selected_max selected_rho',1.e-9)
    for tag,r in az.items():
        compare(r,clean,'n expanded centers switches before',1.e-9)
        if (int(r['n'])!=n or int(r['expanded'])!=n or int(r['switches'])
                or not 0<int(r['centers'])<=min(64,n) or float(r['alpha'])>1.):
            raise ValueError('Invalid fixed-coordinate training support or strength.')
        if tag in AZ[2:]:
            compare(r,normal,'normal_fraction weak',1.e-10)
            if float(r['normal_fraction'])>1 or int(r['weak'])>n:
                raise ValueError('Invalid local noise split.')
        for k in ('explained','p05'):
            value = float(r[k])
            if value>1.+1.e-6 or (tag!='preserve_cov' and
                    not float(noisy[k])-1.e-6<=value<=float(clean[k])+1.e-6):
                raise ValueError('Explained variance outside control bounds.')


def collect(root,dest):
    scores,fits = [],[]
    for seed in (1,4,5):
        for name,K in EXPERTS.items():
            meta = dict(name=name,seed=seed,K=K,d=1 if name=='circle' else 2)
            metrics,fit = {},{}
            for study,tags in [('AZ',AZ),('BC',BC)]:
                folder = root/('study'+study)/str(seed)/name
                extra = {'exact_rms','lower_rms'} if study=='BC' else set()
                batch = read(folder/'metrics.csv',METRICS|extra)
                group = {r['tag']:r for r in batch}
                if len(group)!=len(batch) or set(group)!={'base',*tags}:
                    raise ValueError(f'Incomplete comparison in {folder}')
                for r in batch:
                    if any(r[k]!=str(v) for k,v in meta.items()):
                        raise ValueError(f'Wrong system or seed in {folder}')
                    check_mesh(r,group['base'],study)
                metrics[study] = group
                batch = read(folder/'strength.csv',set(FIT[study].split()))
                modes = AZ if study=='AZ' else ('raw_safe',)
                index = {(r.setdefault('tag','raw_safe'),int(r['expert'])):r for r in batch}
                if len(index)!=len(batch) or set(index)!={(tag,i) for tag in modes for i in range(K)}:
                    raise ValueError(f'Missing or duplicate chart fit in {folder}')
                fit[study] = index
                fits.extend(dict(study=study,**meta,**r) for r in batch)
            az,bc = metrics['AZ'],metrics['BC']
            compare(az['base'],bc['base'],' '.join(METRICS),1.e-9)
            safe = [fit['BC']['raw_safe',i] for i in range(K)]
            for i,row in enumerate(safe):
                compare(row,safe[0],'variance radius',1.e-9)
                check_fit({tag:fit['AZ'][tag,i] for tag in AZ},row)
            if all(float(row['alpha'])==1. for row in safe):
                compare(bc['raw_step'],bc['raw_safe'],' '.join(bc['base'].keys()-{'tag'}),1.e-9)
            for tag in ('base',*AZ,*BC):
                study = 'AZ' if tag in AZ else 'BC'
                scores.append(dict(study=study,**metrics[study][tag]))
    dest.mkdir(parents=True,exist_ok=True)
    table(dest/'direction_mesh.csv',scores)
    table(dest/'direction_mesh_fit.csv',fits)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
