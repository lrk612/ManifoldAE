"""Validate paired chart corrections and their destinations on genuinely shared sites."""
import argparse
from itertools import product
from pathlib import Path

from chord_mesh_report import FIELDS,SEEDS
from domain_report import compare
from gate_direction_report import paired_tracks
from mesh_direction_report import DOMAIN,EXPERTS,FIXED,check_mesh,read
from regression_report import CASES
from report import HERE,rows,table
from return_tracks_report import inspect
from scale_report import read as indexed
from spatial_report import STUDIES
from spatial_training_report import overlap
from step_report import paired


LAND = ('base','field','events','land','joint','safe')
SHIELD = ('base','events','ray','shield','push_ray','push')
GUARD = {'safe','ray','shield','push_ray','push'}
TRIALS = [(LAND,'FH FI FJ FK FL FM FN'),(SHIELD,'FO FP FQ FR FS FT FU')]
SEEN = ('20270314','20270321')
NEW = ('20270418','20270425')


def fits(path,K,tags,sites):
    data = indexed(path,tag=tags[1:],expert=tuple(map(str,range(K))))
    for (tag,k),r in data.items():
        n,t = sites[int(k)]
        if int(r['n'])!=n or int(r['ties'])!=t:
            raise ValueError(f'Changed training sites in {path}.')
        if float(r['bound'])>.50000001 or float(r['step'])>1. or int(r['near'])>150000:
            raise ValueError('Invalid bound, step or shortlist.')
        compare(r,data['events',k],'n ties targets old tie_old old_mse',1.e-10)
        for prefix in ('','tie_'):
            old,new,lost,restored = [int(r[prefix+k]) for k in ('old','outside','lost','rescued')]
            if new!=old+lost-restored or restored>old or max(old,new)>int(r['targets']):
                raise ValueError('Inconsistent change of training overlap.')
        if tag in GUARD:
            if any(int(r[a]) for a in ('lost','tie_lost','own_lost')):
                raise ValueError(f'Lost a previously successful training claim in {path}.')
            if float(r['mse'])>float(r['old_mse'])+1.e-10:
                raise ValueError('A protected chart increased training MSE.')
        if tags==LAND:
            # The first trial logs the final joint step alongside *all* its controls.
            for key in ('near','risk','step','bound'):
                if tag!='safe' and not (tag=='joint' and key in ('near','bound')):
                    r[key]=''
            r.update(iterations='',change='')
    return list(data.values())


def mesh(root,reference,study,tags):
    baseline = {(int(r['seed']),r['name'],r['tag']):r for r in rows(reference/'midplane_mesh.csv')}
    sizes = {(int(r['seed']),r['name'],int(r['expert'])):int(r['n'])
             for r in rows(reference/'midplane_mesh_fit.csv')}
    scores,records = [],[]
    for seed,name in product(SEEDS,EXPERTS):
        K = EXPERTS[name]
        info = dict(seed=seed,name=name,K=K,d=1 if name=='circle' else 2)
        folder = root/('study'+study)/str(seed)/name
        sites = {i:(sizes[seed,name,i],0) for i in range(K)}
        batch = fits(folder/'strength.csv',K,tags,sites)
        records.extend(dict(study=study,**info,**r) for r in batch)
        group = read(folder/'metrics.csv',FIELDS)
        paired(group,tags,DOMAIN.split())
        ref = baseline[seed,name,'base']
        for r in group:
            if any(r[k]!=str(v) for k,v in info.items()):
                raise ValueError('Changed analytic validation mesh.')
            check_mesh(dict(r,tag='raw_step'),ref,'BC')
            compare(r,ref,FIXED,1.e-9)
            if r['tag'] in ('base','field','events'):
                control = baseline[seed,name,'base' if r['tag']=='base' else 'field']
                compare(r,control,' '.join(sorted(FIELDS-{'tag'})),1.e-8)
            scores.append(dict(study=study,**r))
    return dict(mesh=scores,mesh_fit=records)


def training(root,reference,study,tags):
    anchor = {(r['case'],int(r['expert'])):r for r in rows(reference/'spatial_audit.csv')
              if r['tag']=='local'}
    log,records = [],[]
    for case,K in CASES.items():
        folder = root/('study'+study)/case
        info = dict(study=study,case=case,name='ks' if case.startswith('ks') else 'lorenz',K=K,d=2)
        audit = inspect(folder,K,case,anchor,tags)
        for r in audit:
            if r['tag'] in GUARD and (r['added_bad'] or r['added_errors']):
                raise ValueError(f'Failed guard at {case}/{r["expert"]}/{r["tag"]}.')
        log.extend(dict(**info,**r) for r in audit)
        sites = {r['expert']:(r['sites']-r['ties'],r['ties']) for r in audit}
        fit = fits(folder/'fit.csv',K,tags,sites)
        records.extend(dict(**info,**r) for r in fit)
    return dict(audit=log,fit=records)


def evaluation(root,reference,tags,codes):
    train,old,new,probe,double,draw,grid = codes.split()
    extra = {s:(20000,19990,None) for s in NEW}
    studies = {old:STUDIES['BX'],new:{**STUDIES['BY'],'lorenz':{**STUDIES['BY']['lorenz'],**extra}}}
    data = paired_tracks(root,tags,studies,double,draw,tags[1:])
    data['overlap'] = []
    for case,K in CASES.items():
        name = 'ks' if case.startswith('ks') else 'lorenz'
        batch = overlap(root/('study'+probe)/case,K,name,tags=tags,scan=False)
        data['overlap'].extend(dict(study=probe,case=case,name=name,K=K,d=2,**r) for r in batch)
    data.update(training(root,reference,train,tags))
    data.update(mesh(root,reference,grid,tags))
    return data


def common(data,reference):
    """Re-evaluate the unchanged legacy fields and compare the shared controls."""
    for key,items in data.items():
        if key=='fit' or key=='mesh_fit':
            continue
        domains = [k for k in ('case','name','tag','split','policy','expert','seed') if k in items[0]]
        def index(r):
            return tuple(str(r[k]) for k in domains)
        old = {index(r):r for r in rows(reference/('midplane_'+key+'.csv'))
               if r['tag'] in ('base','field') and r.get('split') not in SEEN}
        for r in items:
            if r['tag'] not in ('base','field') or r.get('split') in NEW:
                continue
            ref = old.pop(index(r))
            compare({k:str(v) for k,v in r.items()},ref,' '.join(ref.keys()-{'study'}),1.e-8)
        if old:
            raise ValueError('Missing previous controls for '+key)


def combine(a,b):
    for key,items in a.items():
        keep = ('base','events')
        ids = [k for k in ('case','name','tag','split','policy','expert','seed') if k in items[0]]
        def index(r):
            return tuple(str(r[k]) for k in ids)
        lookup = {index(r):r for r in items if r['tag'] in keep}
        omit = {'study'}
        if key in ('fit','mesh_fit'):
            omit.update(('near','risk','step','bound','iterations','change'))
        for r in b[key]:
            if r['tag'] in keep:
                old = lookup.pop(index(r))
                if r.keys()!=old.keys():
                    raise ValueError('Changed control fields.')
                compare({k:str(v) for k,v in r.items()},{k:str(v) for k,v in old.items()},
                        ' '.join(old.keys()-omit),1.e-9)
            else:
                items.append(r)
        if lookup:
            raise ValueError('Incomplete paired control for '+key)
    return a


def landings(root,data,reference):
    records = []
    overlap_by = {(r['case'],r['split'],r['tag']):r for r in data.get('overlap',())}
    ties = {(r['case'],r['split'],r['tag']):r for r in data.get('boundary',()) if r['policy']=='hermite'}
    prior = {(r['case'],r['split']):r for r in rows(reference/'midplane_boundary.csv')
             if r['tag']=='base' and r['policy']=='hermite'}
    for case in CASES:
        splits = ('standard','bursts','extra') if case.startswith('ks') else (
            '20261218','20261225','20270218','20270225','20270321',*NEW)
        group = indexed(root/'studyFV'/case/'landings.csv',split=splits,part=('shared','tie'),
                        tag=LAND+SHIELD[2:])
        for (s,p,t),r in group.items():
            b = group[s,p,'base']
            n = int(r['n'])
            key = case,s,t
            if n<=0 or n%2 or n!=int(b['n']):
                raise ValueError('Unpaired directions.')
            for metric in ('source','target','joint','accurate','all'):
                a = int(b[metric+'_fail'])
                total,lost,ok = (int(r[metric+'_'+k]) for k in ('fail','lost','rescued'))
                if (lost>n-a or ok>a or a+lost-ok!=total or t=='base' and (lost or ok)):
                    raise ValueError('Invalid tracked changes.')
            for k,i,j in [('all','joint','accurate'),('joint','target','source')]:
                f = lambda label:int(r[label+'_fail'])
                if not max(f(i),f(j))<=f(k)<=f(i)+f(j):
                    raise ValueError('Inconsistent union of failures.')
            if p=='shared' and key in overlap_by:
                ref = overlap_by[key]
                compare(r,dict(n=ref['ordered_pairs'],target_fail=ref['outside'],
                               target_lost=ref['lost'],target_rescued=ref['rescued']),
                        'n target_fail target_lost target_rescued',0.)
            if p=='tie':
                ref = ties.get(key,prior.get((case,s)))
                if ref:
                    if n!=2*int(ref['valid']):
                        raise ValueError('Incorrect Hermite pair count.')
                    if key in ties or t=='base':
                        errors = int(ref['tie_fail'])
                        if not errors<=int(r['accurate_fail'])<=2*errors:
                            raise ValueError('Inconsistent two-sided error count.')
            records.append(dict(case=case,**r))
    return records


def collect(root,dest,reference=HERE/'results'):
    runs = [evaluation(root,reference,tags,ids) for tags,ids in TRIALS]
    data = combine(*runs)
    common(data,reference)
    data['claims'] = landings(root,data,reference)
    dest.mkdir(exist_ok=True,parents=True)
    for key,batch in data.items():
        table(dest/f'landing_{key}.csv',batch)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
