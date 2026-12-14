"""Check observed-state coordinate updates with fixed gates on KS and Lorenz."""
import argparse
import math
from pathlib import Path

from boundary_report import paired
from direction_report import controls,verify_draws
from domain_report import compare
from readout_report import aggregate
from regression_report import BASES,CASES,KS,LORENZ,check_chart,check_probe,indexed
from report import HERE,rows,table
from step_report import check_score


TAGS = ('base','raw_step','raw_safe')
STEPS = {2.**-i for i in range(11)}|{0.}
TRAIN = 'owned train_support train_errors max_train train_pairs train_bad train_flat train_rho train_min_slope'


def strengths(folder,experts,pairs,split):
    fields = 'expert n alpha full_max full_rho selected_max selected_rho variance radius'.split()
    data = {}
    for r in rows(folder/'strength.csv'):
        if (set(r)!=set(fields) or r['expert'] in data
                or not all(0<=float(r[k])<math.inf for k in fields)):
            raise ValueError('Duplicate expert or invalid step diagnostics.')
        data[r['expert']] = r
    if data.keys()!=set(experts):
        raise ValueError('Missing step selection or unexpected expert.')
    for i,r in data.items():
        alpha = float(r['alpha'])
        ok = float(r['full_max'])<=.05 and float(r['full_rho'])<1
        if (alpha not in STEPS or ok!=(alpha==1.) or float(r['selected_max'])>.05
                or float(r['selected_rho'])>=1 or min(float(r[k]) for k in ('variance','radius'))<=0):
            raise ValueError('Invalid step selection or failed training guard.')
        # select uses CPU doubles. The independent pair audit runs on the device.
        for tag,key in [('raw_step','full'),('raw_safe','selected')]:
            q = pairs[split,tag,i]
            if int(r['n'])!=int(q['train_support']):
                raise ValueError('Unexpected step-selection support.')
            compare(q,{'max_train':r[key+'_max'],'train_rho':r[key+'_rho']},'max_train train_rho',1.e-8)
    return data


def check_result(r,base,size,charts):
    check_score(r)
    n,edges,_ = size
    compare(r,base,'n edges fixed switches retained')
    if (int(r['n'])!=n or int(r['points'])!=n or int(r['edges'])!=edges
            or not 0<=int(r['no_expert'])<=int(r['no_common'])<=int(r['actual_bad'])<=n
            or not int(r['no_expert'])<=int(r['owner_bad'])<=int(r['unsupported'])<=n
            or r['no_expert']!=r['none_ok'] or r['actual_bad']!=r['neighborhood_bad']
            or int(r['owner_bad'])!=int(base['owner_bad'])+int(r['damaged'])-int(r['rescued'])
            or int(r['rescued'])>int(base['owner_bad']) or int(r['damaged'])>n-int(base['owner_bad'])):
        raise ValueError('Inconsistent point failures.')
    if (not r['fixed']==r['switches']==r['retained'] or r['retained_ok']!=r['both']
            or any(int(r[k]) for k in ('added','added_ok','removed_ok'))
            or int(r['switches'])>edges or int(r['fail'])!=int(r['switches'])-int(r['both'])):
        raise ValueError('Original switches changed.')
    if (not float(r['single_floor'])<=float(r['graph_floor'])<=float(r['actual_max'])
            or float(r['best_p99'])>float(r['graph_floor'])
            or any(float(v)>float(r[k[:-4]+'_max']) for k,v in r.items() if k.endswith('_p95'))):
        raise ValueError('Invalid extrema or quantiles.')
    accepted = sum(int(q['owned'])>=3 and float(q['max_train'])<=.05 and float(q['train_rho'])<1
                   for q in charts)
    if accepted!=int(r['accepted']) or (r['tag']!='raw_step' and accepted!=len(charts)):
        raise ValueError('Incorrect chart admission or failed safe step.')


def gather(root):
    data = dict(scores=[],charts=[],tangent=[],strength=[])
    scales = {}
    for case,K in CASES.items():
        name,sizes,count = ('ks',KS,4096) if case.startswith('ks') else ('lorenz',LORENZ,5000)
        folder = root/'studyBB'/case
        experts = tuple(map(str,range(K)))
        tests = indexed(folder,'tests','split tag',(sizes,TAGS),name,K)
        pairs = indexed(folder,'pairs','split tag expert',(sizes,TAGS,experts),name,K)
        probes = indexed(folder,'tangent','split tag basis',(sizes,TAGS,BASES),name,K)
        samples = indexed(folder,'samples','tag',(TAGS,),name,K)
        first = next(iter(sizes))
        strength = strengths(folder,experts,pairs,first)
        for i in experts:
            r = strength[i]
            compare(r,scales.setdefault(name,r),'radius variance',1.e-8)
            data['strength'].append(dict(case=case,study='BB',name=name,K=K,d=2,**r))
        for tag in TAGS:
            info = dict(case=case,study='base' if tag=='base' else 'BB')
            gen = samples[tag,]
            for split,size in sizes.items():
                r = tests[split,tag]
                charts = [pairs[split,tag,i] for i in experts]
                if sum(int(q['owned']) for q in charts)!=count:
                    raise ValueError('Training pool changed.')
                check_result(r,tests[split,'base'],size,charts)
                for q in charts:
                    i = q['expert']
                    # Gate membership is fixed, but code slopes can change.
                    base = pairs[split,'base',i]
                    check_chart(q,{**q,**{k:base[k] for k in ('owned','train_support','test_support')}})
                    compare(q,pairs[first,tag,i],TRAIN,1.e-9)
                    alpha = float(strength[i]['alpha'])
                    if tag=='raw_safe' and alpha in (0.,1.):
                        other = 'base' if alpha==0 else 'raw_step'
                        compare(q,pairs[split,other,i],' '.join(k for k in q if k!='tag'),1.e-9)
                    data['charts'].append(dict(**info,**q))
                for basis in BASES:
                    q = probes[split,tag,basis]
                    base = probes[split,'base',basis]
                    fixed = {k:base[k] for k in ('n','directions','overlap','sites')}
                    check_probe(q,{**q,**fixed},size,sum(int(v['test_support']) for v in charts))
                    if (float(q['sigma_min'])>float(q['sigma_max']) or float(q['smallest_ratio'])>1.
                            or int(q['near_zero'])>int(q['sites'])
                            or bool(int(q['near_zero']))!=(float(q['sigma_min'])<=1.e-8)):
                        raise ValueError('Invalid coordinate differential.')
                    data['tangent'].append(dict(**info,**q))
                data['scores'].append(dict(**info,**r,**aggregate(charts),soft_w1=gen['soft_w1'],
                                           hard_w1=gen['hard_w1']))
    return data


def collect(root,dest,reference=HERE/'results'):
    data = gather(root)
    data['boundary'],data['noise'] = paired(root,data['scores'],{'BB':TAGS[1:]},{'BD':TAGS},'BD')
    controls(data,reference)
    data['draws'] = verify_draws(root,reference,'studyBF',TAGS)
    dest.mkdir(parents=True,exist_ok=True)
    for name,batch in data.items():
        table(dest/f'observed_{name}.csv',batch)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--reference',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest,cfg.reference)
