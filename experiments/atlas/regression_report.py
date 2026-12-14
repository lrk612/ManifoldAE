"""Pair fixed-code regression experiments against the same held-out controls."""
import argparse
import math
from itertools import product
from pathlib import Path

from domain_report import compare
from readout_report import aggregate
from report import HERE,rows,table
from step_report import check_score


STUDIES = {'AO':('linear','quadratic'),'AP':('value','jet'),
           'AQ':('drift','span','weak'),'AR':('coarse','more','chord'),
           'AS':('dense','edges','slopes'),'AU':('obs_cov','code_cov','noise_cov')}
CASES = {'ks':4,'ksd':4,'l8':8,'l23':23}
# Frames, temporal edges and points with a resolved second PCA direction.
KS = {'standard':(1313,1312,527),'bursts':(8988,8560,8862),'val_bursts':(8988,8560,8909)}
LORENZ = {seed:(20000,19990,20000) for seed in ('20261218','20261225')}
BASES = ('trajectory','pca32')
REQUIRED = {'tests':'name K d hard soft soft_check noisy_check gap_max side_max transition_max '
                    'transition_c1_max cycle_max cycle_jac_max',
            'tangent':'name jvp_check sigma_min sigma_max routing_max',
            'samples':'name K soft_w1 hard_w1','strength':'n centers before after',
            'pairs':'name owned train_support test_support'}


def indexed(folder,file,keys,levels,name,K):
    data = {}
    for r in rows(folder/(file+'.csv')):
        if not set(REQUIRED[file].split())<=r.keys() or None in r:
            raise ValueError(f'Missing or malformed fields in {folder}/{file}')
        key = tuple(r[k] for k in keys.split())
        if key in data or r.get('name',name)!=name or int(r.get('K',K))!=K or int(r.get('d',2))!=2:
            raise ValueError(f'Duplicate or unmatched model in {folder}/{file} {key}')
        for k,v in r.items():
            if k in ('name','tag','split','basis'):
                continue
            if file=='pairs' and v=='' and k.endswith(('_rho','_min_slope','max_test','max_train')):
                continue
            if not v or not math.isfinite(float(v)) or float(v)<0:
                raise ValueError(f'Invalid {k}={v} in {folder}/{file} {key}')
        data[key] = r
    if set(data)!=set(product(*levels)):
        raise ValueError(f'Incomplete or unexpected controls in {folder}/{file}')
    return data


def check_chart(r,ref):
    compare(r,ref,'owned train_support test_support train_min_slope test_min_slope cross_min_slope',1.e-10)
    a,b = int(r['train_support']),int(r['test_support'])
    for side,n in (('train',a),('test',b)):
        if (int(r[side+'_errors'])>n or bool(n)!=bool(r['max_'+side])
                or (n and (float(r['max_'+side])>.05)!=bool(int(r[side+'_errors'])))):
            raise ValueError('Inconsistent chart point errors.')
    # The paired pools have no repeated points within the 1e-12 exclusion radius.
    for side,n in (('train',a*(a-1)//2),('test',b*(b-1)//2),('cross',a*b)):
        bad,flat = int(r[side+'_bad']),int(r[side+'_flat'])
        rho,slope = r[side+'_rho'],r[side+'_min_slope']
        if (int(r[side+'_pairs'])!=n or max(bad,flat)>n or bool(n)!=bool(rho) or bool(n)!=bool(slope)
                or (n and ((float(rho)>=1)!=bool(bad) or (float(slope)<=1.e-10)!=bool(flat)))):
            raise ValueError(f'Invalid {side} pair counts.')


def check_test(r,ref,size,charts,*,guarded=True):
    check_score(r)
    n,edges,_ = size
    compare(r,ref,'n edges fixed switches retained')
    if (int(r['n'])!=n or int(r['points'])!=n or int(r['edges'])!=edges
            or not 0<=int(r['no_expert'])<=int(r['no_common'])<=int(r['actual_bad'])<=n
            or not int(r['no_expert'])<=int(r['owner_bad'])<=int(r['unsupported'])<=n
            or r['no_expert']!=r['none_ok'] or r['actual_bad']!=r['neighborhood_bad']
            or int(r['owner_bad'])!=int(ref['owner_bad'])+int(r['damaged'])-int(r['rescued'])):
        raise ValueError('Inconsistent point or edge comparison.')
    if (not r['fixed']==r['switches']==r['retained'] or r['retained_ok']!=r['both']
            or any(int(r[k]) for k in ('added','added_ok','removed_ok'))
            or int(r['switches'])>edges or int(r['fail'])!=int(r['switches'])-int(r['both'])):
        raise ValueError('Inconsistent fixed switch set.')
    accepted = sum(int(q['owned'])>=3 and float(q['max_train'])<=.05 and float(q['train_rho'])<1
                   for q in charts)
    if accepted!=int(r['accepted']):
        raise ValueError('Training admission and domain audit disagree.')
    if guarded and r['tag'] not in STUDIES['AO'] and accepted<len(charts):
        raise ValueError('Guarded update failed training admission.')


def check_probe(r,ref,size,sites):
    check_score(r)
    compare(r,ref,'n directions overlap sites near_zero sigma_min sigma_max smallest_ratio',1.e-9)
    n,d = (size[0],1) if r['basis']=='trajectory' else (size[2],2)
    if (int(r['n'])!=n or int(r['directions'])!=d or not n<=int(r['sites'])<=sites
            or d==1 and int(r['sites'])!=sites or int(r['overlap'])>n
            or int(r['fixed_bad'])>n or int(r['removed'])>int(r['fixed_bad'])
            or int(r['added'])>n-int(r['fixed_bad'])):
        raise ValueError('Invalid tangent support or derivative counts.')
    for k,count in (('soft',n),('domain',int(r['sites']))):
        bad = int(r[k+'_bad'])
        high = float(r[k+'_max'])
        if bad>count or bool(bad)!=(high>=1) or float(r[k+'_p95'])>high:
            raise ValueError('Invalid derivative extrema.')


def gather(root,studies):
    """Validate each study before writing any of its dependent tables."""
    scores,detail,tangent,fits = [],[],[],[]
    for case,K in CASES.items():
        name,sizes,count = ('ks',KS,4096) if case.startswith('ks') else ('lorenz',LORENZ,5000)
        experts = tuple(map(str,range(K)))
        reference,training = {},{}
        for study in sorted(studies):
            folder = root/('study'+study)/case
            variants = studies[study]
            tags = ('base',*variants)
            tests = indexed(folder,'tests','split tag',(sizes,tags),name,K)
            pairs = indexed(folder,'pairs','split tag expert',(sizes,tags,experts),name,K)
            probes = indexed(folder,'tangent','split tag basis',(sizes,tags,BASES),name,K)
            samples = indexed(folder,'samples','tag',(tags,),name,K)
            fit = indexed(folder,'strength','tag expert',(variants,experts),name,K)
            if study=='AS':
                edges = {i:fit['edges',i] for i in experts}
            for tag in tags:
                gen = samples[tag,]
                for split,size in sizes.items():
                    row = tests[split,tag]
                    charts = [pairs[split,tag,i] for i in experts]
                    dirs = [probes[split,tag,b] for b in BASES]
                    if sum(int(q['owned']) for q in charts)!=count:
                        raise ValueError('Training pool changed.')
                    for q in charts:
                        check_chart(q,pairs[split,'base',q['expert']])
                        original = pairs[next(iter(sizes)),tag,q['expert']]
                        compare(q,original,'owned train_support train_errors max_train train_pairs '
                                'train_bad train_flat train_rho train_min_slope',1.e-9)
                    check_test(row,tests[split,'base'],size,charts)
                    for q in dirs:
                        check_probe(q,probes[split,'base',q['basis']],size,
                                    sum(int(v['test_support']) for v in charts))
                    # Verify every repeated control, including its generation and all expert rows.
                    if tag=='base':
                        block = [gen,row,*charts,*dirs]
                        if split in reference:
                            for q,old in zip(block,reference[split]):
                                if q.keys()!=old.keys():
                                    raise ValueError('Control schema changed.')
                                compare(q,old,' '.join(q),1.e-9)
                            continue
                        reference[split] = block
                    info = dict(case=case,study='base' if tag=='base' else study)
                    scores.append(dict(**info,**row,**aggregate(charts),soft_w1=gen['soft_w1'],
                                       hard_w1=gen['hard_w1']))
                    detail.extend(dict(**info,**q) for q in charts)
                    tangent.extend(dict(**info,**q) for q in dirs)
            for tag in variants:
                for i in experts:
                    r = fit[tag,i]
                    n = int(pairs[next(iter(sizes)),tag,i]['train_support'])
                    compare(r,training.setdefault(i,r),'n before',1.e-8)
                    limit = 64 if study in ('AR','AS','AU','AX','BG') else 256
                    if int(r['n'])!=n or not 0<int(r['centers'])<=limit:
                        raise ValueError('Wrong fit size.')
                    if study=='AO' and 'd' not in r:
                        raise ValueError('Missing regression dimension.')
                    if study!='AO':
                        if not 0<=float(r['alpha'])<=1 or int(r['expanded'])<n:
                            raise ValueError('Invalid guard strength or support.')
                        other = 'more' if study=='AR' and tag=='chord' else variants[0]
                        keys = 'centers' if study=='AR' and tag=='more' else 'centers expanded'
                        if study=='AS':
                            if int(r['switches'])<0:
                                raise ValueError('Invalid training switch count.')
                            other = 'dense' if tag=='dense' else 'edges'
                            keys = 'centers expanded switches'
                            compare(r,fit['dense',i],'centers switches')
                            if int(r['expanded'])<int(fit['dense',i]['expanded']):
                                raise ValueError('Missing core members on temporal edges.')
                        if study in ('AU','AX','BG'):
                            keys = 'centers expanded switches'
                            if max(float(r[k]) for k in ('explained','p05'))>1.+1.e-6:
                                raise ValueError('Invalid local affine explained fraction.')
                            if tag=='noise_cov' and any(float(r[k])>float(fit['code_cov',i][k])+1.e-6
                                                        for k in ('explained','p05')):
                                raise ValueError('Noise cannot increase affine explained variance.')
                            if 'AS' in studies:
                                compare(r,edges[i],keys)
                        compare(r,fit[other,i],keys)
                        if tag=='coarse' and int(r['expanded'])!=n:
                            raise ValueError('Coarse control used additional training points.')
                    fits.append({'case':case,'study':study,'name':name,'K':K,'d':2,**r})
    return dict(scores=scores,charts=detail,tangent=tangent,fit=fits)


def collect(root,dest,studies=None):
    studies = tuple(STUDIES if studies is None else studies)
    if not studies or len(set(studies))!=len(studies) or not set(studies)<=STUDIES.keys():
        raise ValueError('Expected distinct regression study codes.')
    data = gather(root,{s:STUDIES[s] for s in studies})
    dest.mkdir(exist_ok=True,parents=True)
    for key,batch in data.items():
        table(dest/f'regression_{key}.csv',batch)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--studies',choices=STUDIES,nargs='+')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest,cfg.studies)
