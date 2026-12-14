"""Validate constrained fits against reloaded modules and independent root searches."""
import argparse
from collections import defaultdict
from itertools import product
import math
from pathlib import Path

from arc_report import grid
from edge_report import roots,scores
from report import HERE,rows,table
from trust_summary import CASES,KS,LORENZ,NEW,OLD,summary


TAGS = OLD+NEW[1:]


def fits(data,replay,K):
    models = grid(data,'expert tag',product(map(str,range(K)),NEW[1:]))
    check = grid(replay,'expert tag',product(map(str,range(K)),NEW))
    for (k,t),r in models.items():
        base,now = check[k,'base'],check[k,t]
        for f in ('points','point_lost','pairs','before','after','lost','rescued'):
            if int(r[f])!=int(now[f]):
                raise ValueError(f'Replay counts changed at {k}, {t}, {f}.')
        for f,source,q in [('rms',base,'rms'),('updated',now,'rms'),('drift',now,'drift')]:
            if not abs(float(r[f])-float(source[q]))<=1.e-11:
                raise ValueError('Nonlinear replay changed.')
        pos = ('multiplier','cuts','relative','rms','updated','drift','variation','updated_variation')
        if (not all(0<=float(r[f])<math.inf for f in pos) or not 0<=float(r['step'])<=1
                or (int(r['cuts']) and t!='project') or (t=='budget' and float(r['step'])!=1)):
            raise ValueError('Invalid constrained fit.')
        if t=='ray':
            trial = models[k,'budget']
            if not math.isclose(float(r['relative']),float(r['step'])*float(trial['relative']),
                                rel_tol=1.e-9,abs_tol=1.e-11):
                raise ValueError('Shortened ray changed length.')
    return data


def verify(data,overlap,audits,splits,K):
    metrics = scores(data,splits,TAGS,K)
    check = grid(metrics,'split tag',product(splits,TAGS))
    audit = grid(audits,'split tag',product(splits,TAGS))
    for key,r in check.items():
        ref = check[key[0],'base']
        if not (0<=int(r['shared_fail'])<=int(r['shared']) and
                all(0<=float(r[f])<1.e-5 for f in ('soft_check','noisy_check'))):
            raise ValueError('Invalid handoff or soft inference check.')
        if any(r[f]!=ref[f] for f in ('shared_fail','tie_fail')):
            raise ValueError('Changed protected handoff.')
        if int(r['support'])!=audit[key]['points']:
            raise ValueError('Changed chart membership count.')
    sizes = {(s,f):int(check[s,'base'][f]) for s in splits
             for f in ('shared','tie') if int(check[s,'base'][f])}
    log = grid(overlap,'split part',sizes)
    for key,r in log.items():
        if any(int(r[f])!=sizes[key] for f in ('n',*NEW[1:])):
            raise ValueError('Missing overlap sites.')
    return metrics


def endpoints(data,reference,splits,K):
    idx = grid(data,'split tag expert',product(splits,('base','project'),map(str,range(K))))
    ref = {(r['split'],r['tag'],r['expert']):int(r['inside']) for r in reference}
    counts = ('roots','none','partial','full','violated','full_violated','full_point','full_clean')
    metrics = ('code_gap_max','decode_gap_max','ratio_error_max')
    for key,r in idx.items():
        n,none,part,full,bad,seen,point,ok = (int(r[f]) for f in counts)
        if not (n==ref[key]==none+part+full and min(none,part,full)>=0
                and 0<=seen<=bad<=seen+part and 0<=point<=full
                and max(0,full-seen-point)<=ok<=full-max(seen,point)
                and all(0<=float(r[f])<math.inf for f in metrics)):
            raise ValueError('Inconsistent endpoint replay.')
    for s,t in product(splits,('base','project')):
        group = [idx[s,t,str(k)] for k in range(K)]
        out = {f:sum(int(r[f]) for r in group) for f in counts}
        out.update({f:max(float(r[f]) for r in group) for f in metrics})
        yield dict(split=s,tag=t,**out)


def density(data,reference,splits):
    expected = {(r['split'],r['expert']):r for r in reference
                if r['split'] in splits and r['tag']=='project' and int(r['roots'])}
    sizes = ('1','2','4','8','16','32','64')
    idx = grid(data,'split expert parts',((*key,d) for key in expected for d in sizes))
    fields = ('roots','full','violated','full_clean')
    for (s,k,d),r in idx.items():
        ref = expected[s,k]
        n,full,bad,ok = (int(r[f]) for f in fields)
        if (n!=int(ref['roots']) or not 0<=ok<=full<=n or not 0<=bad<=n-ok
                or (d=='1' and any(r[f]!=ref[f] for f in fields))):
            raise ValueError('Changed endpoint grid or crossing population.')
    for s,d in product(splits,sizes):
        group = [idx[s,k,d] for name,k in expected if name==s]
        yield dict(split=s,parts=d,**{f:sum(int(r[f]) for r in group) for f in fields})


def curves(data,splits,K):
    index = grid(data,'split side tick',product(splits,('0','1'),map(lambda i:str(i/64),range(65))))
    for s in splits:
        for side in ('0','1'):
            part = [index[s,side,str(i/64)] for i in range(65)]
            same = ('track','frame','root','expert','dist')
            if any(len({r[f] for r in part})!=1 for f in same):
                raise ValueError('Changed crossing labels.')
            first = part[0]
            if not (0<int(first['frame'])+1<2000 and 0<=int(first['track'])<10
                    and 0<=int(first['expert'])<K and 0<float(first['root'])<1
                    and 1.e-5<float(first['dist'])<math.inf
                    and all(math.isfinite(float(v[f])) for v in part for f in ('z1','z2','error'))
                    and all(0<=float(v['error'])<=.05 for v in (part[0],part[-1]))):
                raise ValueError('Invalid sampled trace.')
        if any(index[s,'0','0.0'][f]!=index[s,'1','0.0'][f] for f in ('dist','expert')):
            raise ValueError('Different chart or crossing.')
    return data


def chords(data,ref,splits,K):
    idx = grid(data,'split expert rule',product(splits,map(str,range(K)),('both','either')))
    expected = {(r['split'],r['expert']):int(r['roots']) for r in ref if r['tag']=='project'}
    fields = ('roots','pairs','proposed','found','detected')
    for (s,k,t),r in idx.items():
        n,p,m,f,d = map(int,(r[q] for q in fields))
        strict = idx[s,k,'both']
        if not (n==expected[s,k] and 0<=f<=min(p,m) and f<=d<=n-(p-f)
                and (p>0)==(n>0) and (d>0)==(f>0)
                and p==int(strict['pairs']) and all(int(r[q])>=int(strict[q]) for q in fields)):
            raise ValueError('Changed reference or invalid chord coverage.')
    for s,t in product(splits,('both','either')):
        group = [idx[s,str(k),t] for k in range(K)]
        yield dict(split=s,rule=t,**{f:sum(int(r[f]) for r in group) for f in fields})


def collect(root,dest):
    results = defaultdict(list)
    results['summary'] = summary(root)
    for case,K in CASES.items():
        def get(job,key):
            return rows(root/('study'+job)/case/(key+'.csv'))
        def add(name,data):
            results[name].extend(dict(case=case,**r) for r in data)
        held = KS if case.startswith('ks') else LORENZ
        audits = [r for r in results['summary'] if r['case']==case and r['split']!='train']
        add('fit',fits(get('JC','fit'),get('JD','audit'),K))
        add('roots',roots(get('JH','roots'),('train',),TAGS,K,4))
        search = get('JI','roots')
        add('roots',roots(search,held,TAGS,K,16))
        add('corners',endpoints(get('JL','corners'),search,held,K))
        subset = held if case.startswith('ks') else held[-2:]
        add('chords',chords(get('JO','chords'),get('JL','corners'),subset,K))
        if not case.startswith('ks'):
            add('density',density(get('JN','density'),get('JL','corners'),held[-2:]))
            add('trace',curves(get('JN','trace'),held[-2:],K))
        checks = get('JK','overlap')
        add('scores',verify(get('JJ','scores'),checks,audits,held,K))
        add('overlap',checks)
        for seed in ('9501','9502','9503','9504'):
            data = get('JF' if int(seed)<9503 else 'JG',seed)
            grid(data,'tag',[(t,) for t in NEW])
            if any(r['seed']!=seed or int(r['K'])!=K or not 0<=float(r[q])<math.inf
                   for r in data for q in ('soft_w1','hard_w1')):
                raise ValueError('Inconsistent paired sampling.')
            add('samples',data)
    dest.mkdir(exist_ok=True,parents=True)
    for name,data in results.items():
        table(dest/f'trust_{name}.csv',data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
