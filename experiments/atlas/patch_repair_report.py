"""Pair local decoder repairs with the original model and the full secant update."""
import argparse
import math
from pathlib import Path

from report import HERE,NAMES,rows,table
from segment_report import CASES,FRESH,KS,LORENZ,indexed,read,require,same
from weld_report import change,fits,pair_counts,soft


METHODS = ('local','limited','jet','protected')
TAGS = ('base',)+METHODS
GUARDS = {'limited':'local','protected':'jet'}


def reference(key,fields,tag='base'):
    data = rows(HERE/'results'/f'weld_{key}.csv')
    data = [r for r in data if r['tag']==tag]
    result = {tuple(r[k] for k in fields.split()):r for r in data}
    require(len(result)==len(data),f'Duplicate {key} reference.')
    return result


def controls(row,old):
    """Compare every reported field. Large integer counts must match exactly."""
    for k,v in row.items():
        if str(v).isdigit():
            require(str(v)==old[k],f'Inconsistent reference count {k}.')
        else:
            same(row,old,(k,))


def risk_counts(data,K,ref):
    by_id = indexed(data,('expert',),[(str(i),) for i in range(K)])
    for r in data:
        n,lost,eligible = (int(r[k]) for k in ('n','lost','eligible'))
        require(0<=int(r['retained'])<=int(r['roots']) and 0<=lost<=eligible<=n*(n-1)//2,
                'Invalid root or pair population.')
        require(int(r['top_n'])==(n+99)//100 and 0<=int(r['top_lost'])<=lost
                and 0<=int(r['affected'])<=min(n,2*lost),'Invalid concentration counts.')
        for site in ('shared','switch','root','opposite'):
            a,b = int(r[site+'_lost']),int(r[site+'_eligible'])
            require(0<=a<=b<=eligible and 0<=lost-a<=eligible-b,'Invalid site counts.')
            if site!='opposite':
                require(0<=int(r[site+'_n'])<=n,'Invalid site population.')
        for k in ('eligible','lost'):
            require(int(r['opposite_'+k])<=int(r['root_'+k]),'Unexpected opposite-edge pair.')
    totals = {k:sum(int(r[k]) for r in data) for k in ('n','lost','eligible')}
    require(totals['n']==int(ref['n']) and totals['lost']==int(ref['lost']) and
            totals['eligible']==int(ref['pairs'])-int(ref['before']),'Mismatched secant replay.')
    return {i:r for (i,),r in by_id.items()}


def fitted(data,K,d,prior,mesh=False):
    by_id = {(r['tag'],r['expert']):r for r in fits(data,METHODS,K,d,mesh=mesh)}
    for (tag,i),r in by_id.items():
        same(r,prior[i],('n','d','centers','contacts','ties','before'))
        require(all(math.isfinite(float(r[k])) and float(r[k])>=0
                    for k in ('before','after','change','deviation')),'Invalid correction size.')
        step = float(r['step'])
        if tag in GUARDS:
            raw = by_id[GUARDS[tag],i]
            require(0<=step<=1 and float(r['after'])<=float(r['before'])+1.e-12
                    and r['risk']==raw['risk'] and math.isclose(float(r['change']),
                    step*float(raw['change']),abs_tol=1.e-10),'Invalid guarded update.')
        else:
            require(step==1.,'Unguarded step was scaled.')
    return by_id


def paired(data,K,baseline,training=None):
    values = list(pair_counts(data,TAGS,K,training is not None))
    controls(values[0],baseline)
    if training is not None:
        risks,models = training
        for r in data:
            tag,i = r['tag'],r['expert']
            require(r['n']==risks[i]['n'] and
                    int(r['pairs'])-int(r['before'])==int(risks[i]['eligible']),
                    'Mismatched training population.')
            if tag in GUARDS:
                require(int(r['lost'])==int(r['new_errors'])==0,'Training guard violated.')
            elif tag!='base':
                require(r['lost']==models[tag,i]['risk'],'Mismatched fitted risk.')
    return values


def contact(r,b):
    same(r,b,'switches brackets hidden multi valid eq_error interrupted'.split())
    n = int(r['valid'])
    require(n+int(r['interrupted'])==int(r['brackets']) and 0<=float(r['eq_error'])<=1.e-8
            and 0<=int(r['soft_bad'])<=n,'Invalid dense switch audit.')
    change(b['failed'],r['failed'],r['lost'],r['rescued'],2*n)
    a,c = int(r['outside']),int(r['inaccurate'])
    require(0<=min(a,c) and max(a,c)<=int(r['failed'])<=a+c,'Invalid switch counts.')
    require(all(math.isfinite(float(v)) and float(v)>=0 for k,v in r.items()
                if k.endswith(('_p95','_max','_rms'))),'Invalid contact residual.')


def landing(r,b):
    require(r['n']==b['n'],'Changed overlap population.')
    for key in ('target','source','joint','accurate','all'):
        change(b[key+'_fail'],r[key+'_fail'],r[key+'_lost'],r[key+'_rescued'],r['n'])
    for first,second,both in [('target','source','joint'),('joint','accurate','all')]:
        a,c,total = [int(r[k+'_fail']) for k in (first,second,both)]
        require(max(a,c)<=total<=a+c,'Invalid failure union.')


def confirm(root,case,K,add):
    """Locked pair before testing additional starts and new generation seeds."""
    tags = ('base','protected')
    for seed in range(9621,9625):
        data = read(root,'NT' if seed<9623 else 'NU',case,str(seed))
        indexed(data,('tag',),[(t,) for t in tags])
        for r in data:
            require(int(r['seed'])==seed and int(r['K'])==K and
                    all(math.isfinite(float(r[k])) and float(r[k])>=0 for k in ('soft_w1','hard_w1')),
                    'Invalid additional generation pair.')
            add('samples',case,r)
    if case.startswith('k'):
        return
    splits = ('20270919','20270926')
    grid = [(s,t) for s in splits for t in tags]
    score = indexed(read(root,'NW',case,'scores'),('split','tag'),grid)
    ties = indexed(read(root,'NV',case,'contact'),('split','tag'),grid)
    sites = indexed(read(root,'NW',case,'landing'),('split','tag','part'),
                    [(s,t,p) for s,t in grid for p in ('tie','shared')])
    pairs = read(root,'NW',case,'pairs')
    require({r['split'] for r in pairs}==set(splits),'Unexpected additional split.')
    for s in splits:
        totals = list(pair_counts([r for r in pairs if r['split']==s],tags,K,False))
        for r in totals:
            add('pairs',case,r,split=s)
        for t in tags:
            u,v = score[s,t],ties[s,t]
            soft(u)
            require(int(u['n'])==20000,'Changed sample count.')
            contact(v,ties[s,'base'])
            add('contact',case,v)
            add('scores',case,u)
            for p in ('tie','shared'):
                q = sites[s,t,p]
                landing(q,sites[s,'base',p])
                add('landing',case,q)


def collect(root,dest):
    tables = {}
    def add(key,case,row,**fields):
        tables.setdefault(key,[]).append(dict(case=case,**fields,**row))

    prior = {k:reference(k,'case split') for k in ('scores','contact','pairs')}
    overlaps = reference('landing','case split part')
    secant = reference('pairs','case split','secant')
    coeff = reference('fit','case expert','secant')
    samples = reference('samples','case seed')
    for case,K in CASES.items():
        splits = KS if case.startswith('k') else LORENZ+FRESH
        risks = risk_counts(read(root,'NA',case,'risk'),K,secant[case,'train'])
        earlier = {str(i):coeff[case,str(i)] for i in range(K)}
        models = fitted(read(root,'NB',case,'fit'),K,2,earlier)
        for i,r in risks.items():
            require(r['n']==earlier[i]['n'],'Different expert support.')
            add('risk',case,r)
        for r in models.values():
            add('fit',case,r)
        grid = [(s,t) for s in splits for t in TAGS]
        scores = indexed(read(root,'ND',case,'scores'),('split','tag'),grid)
        ties = indexed(read(root,'NC',case,'contact'),('split','tag'),grid)
        sites = indexed(read(root,'ND',case,'landing'),('split','tag','part'),
                        [(s,t,p) for s,t in grid for p in ('tie','shared')])
        for s,t in grid:
            score,v = scores[s,t],ties[s,t]
            soft(score)
            require(score['n']==scores[s,'base']['n'] and 0<=int(score['bad'])<=int(score['n']),
                    'Invalid reconstruction population.')
            contact(v,ties[s,'base'])
            for key,r in [('contact',v),('scores',score)]:
                if t=='base':
                    controls(r,prior[key][case,s])
                add(key,case,r)
            for part in ('tie','shared'):
                r = sites[s,t,part]
                if t=='base':
                    controls(r,overlaps[case,s,part])
                landing(r,sites[s,'base',part])
                add('landing',case,r)
        held = read(root,'ND',case,'pairs')
        require({r['split'] for r in held}==set(splits),'Unexpected split.')
        for s in ('train',)+splits:
            training = (risks,models) if s=='train' else None
            records = read(root,'NE',case,'pairs') if training else [r for r in held if r['split']==s]
            for r in paired(records,K,prior['pairs'][case,s],training):
                add('pairs',case,r,split=s)

    for case,K in CASES.items():
        for seed in range(9501,9505):
            data = read(root,'NH' if seed<9503 else 'NI',case,str(seed))
            idx = indexed(data,('tag',),[(t,) for t in TAGS])
            ref = samples[case,str(seed)]
            controls(idx['base',],ref)
            for r in data:
                same(r,ref,('K','seed','name'))
                require(all(math.isfinite(float(r[k])) and float(r[k])>=0 for k in ('soft_w1','hard_w1')),
                        'Invalid generation distance.')
                add('samples',case,r)

        confirm(root,case,K,add)
    meshes = reference('mesh','case route seed')
    coeff = reference('mesh_fit','case route seed expert','secant')
    for name in NAMES:
        for seed in (1,4,5):
            for route,job in [('base','NF'),('normal','NG')]:
                key = (name,route,str(seed))
                ref = meshes[key]
                K = int(ref['K'])
                folder = f'{seed}/{name}'
                data = read(root,job,folder,'metrics')
                idx = indexed(data,('tag',),[(t,) for t in TAGS])
                controls(idx['base',],ref)
                earlier = {str(i):coeff[key+(str(i),)] for i in range(K)}
                params = read(root,job,folder,'strength')
                for r in fitted(params,K,int(ref['d']),earlier,mesh=True).values():
                    add('mesh_fit',name,r,route=route,seed=seed)
                for r in data:
                    soft(r)
                    same(r,ref,'name seed K d support n sites ordered_pairs ordered_triples'.split())
                    require(r['test_pairs']==ref['test_pairs'],'Changed mesh test pairs.')
                    add('mesh',name,r,route=route)
    dest.mkdir(parents=True,exist_ok=True)
    for key,data in tables.items():
        table(dest/f'patch_repair_{key}.csv',data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
