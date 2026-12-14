"""Pair held-out code distances, oracle steps and fixed-support chart encoders."""
import argparse
from itertools import product
import math
from pathlib import Path

from boundary_report import EXTREMA
from domain_report import compare
from regression_report import CASES
from report import HERE,rows,table
from step_report import check_score


JOBS = ('FY','GA','FZ')
TAGS = ('base','second','score','mild','both')
KS = (('standard','bursts'),('extra',))
LORENZ = (('20270418','20270425'),('20270321','20270502','20270509'))
SIZE = {'standard':1313,'bursts':8988,'extra':210}
PARTS = ('shared','tie')


def read(path,**axes):
    data = {}
    for row in rows(path):
        key = tuple(row[k] for k in axes)
        if key in data or None in row or None in row.values():
            raise ValueError(f'Repeated or malformed row {key} in {path}.')
        for k,v in row.items():
            if k in axes or k in ('name','policy'):
                continue
            if v=='' and k in ('minimum','minimum_bad'):
                continue
            if v=='' and path.stem=='tangent' and k.startswith(('fail_','pass_')):
                continue
            if not 0<=float(v)<math.inf:
                raise ValueError(f'Invalid {k} in {path}.')
        data[key] = row
    if set(data)!=set(product(*axes.values())):
        raise ValueError(f'Changed comparison in {path}.')
    return data


def check_code(r):
    n,m,b,s,h,f,g = [int(r[k]) for k in 'test pairs bad small bad_small flat severe'.split()]
    if (int(r['train'])<3 or n>SIZE.get(r['split'],20000) or m>n*(n-1)//2
            or not g<=h<=min(b,s) or b+s-h>m or f>s):
        raise ValueError('Invalid chart or secant denominators.')
    if bool(m)!=bool(r['minimum']) or bool(b)!=bool(r['minimum_bad']):
        raise ValueError('Missing or spurious slope.')
    if m and ((float(r['minimum'])<.1)!=bool(s) or (float(r['minimum'])<=1.e-10)!=bool(f)):
        raise ValueError('Inconsistent minimum slope.')
    if b and ((float(r['minimum_bad'])<.1)!=bool(h) or (float(r['minimum_bad'])<.01)!=bool(g)
              or float(r['minimum_bad'])<float(r['minimum'])):
        raise ValueError('Inconsistent compression on failing pairs.')


def probe(root):
    codes,events = {},{}
    for case,K in CASES.items():
        path = root/'studyFX'/case
        splits = KS[0] if case.startswith('ks') else LORENZ[0]+LORENZ[1]
        experts = tuple(map(str,range(K)))
        for (s,i),r in read(path/'codes.csv',split=splits,expert=experts).items():
            check_code(r)
            codes[case,s,i] = dict(case=case,study='FX',**r)
        for (s,),r in read(path/'tangent.csv',split=splits).items():
            n,f = int(r['n']),int(r['fail'])
            if n%2 or max(int(r['weak']),int(r['rescued']))>f or int(r['lost'])>n-f:
                raise ValueError('Invalid oracle counts.')
            for prefix,size in [('pass',n-f),('fail',f)]:
                for k in ('leverage','length','slope'):
                    value = r[prefix+'_'+k]
                    if bool(value)!=bool(size) or (k=='leverage' and size and float(value)>1.+1.e-10):
                        raise ValueError('Invalid tangent summary.')
            events[case,s] = dict(case=case,study='FX',**r)
    return codes,events


def check_claim(r,b,tie):
    n = int(r['n'])
    if n<=0 or n%2 or n!=int(b['n']):
        raise ValueError('Unpaired handoff directions.')
    for metric in ('target','source','joint','accurate','all'):
        before = int(b[metric+'_fail'])
        after,lost,saved = (int(r[metric+'_'+i]) for i in ('fail','lost','rescued'))
        if (lost>n-before or saved>before or before+lost-saved!=after
                or r['tag']=='base' and (lost or saved)):
            raise ValueError('Inconsistent rescue or loss count.')
    for key,left,right in [('joint','source','target'),('all','joint','accurate')]:
        union,u,v = (int(r[k+'_fail']) for k in (key,left,right))
        if not max(u,v)<=union<=u+v:
            raise ValueError('Invalid union of failures.')
    if r['part']=='tie':
        errors = int(tie['tie_fail'])
        if n!=2*int(tie['valid']) or not errors<=int(r['accurate_fail'])<=2*errors:
            raise ValueError('Two-sided and directed handoffs disagree.')


def check_tie(row,base):
    compare(row,base,'switches inside valid interrupted eq_error',0.)
    n,v,b,f = (int(row[k]) for k in ('switches','valid','tie_fail','fail'))
    skip,one,two,both = (int(row[k]) for k in ('interrupted_fail','endpoint_only','tie_only','both_failed'))
    if (row['policy']!='hermite' or float(row['eq_error'])>1.e-8
            or not 0<v<=n or v+int(row['interrupted'])!=n or skip>n-v or one+two+both>v
            or f!=one+both+skip or b!=two+both or int(row['inside'])>n
            or f!=int(row['fail_inside'])+int(row['only_outside'])
            or int(row['failed_owner'])>int(row['fail_inside']) or int(row['only_outside'])>n-int(row['inside'])
            or bool(b)!=(float(row['tie_side_max'])>.05) or bool(f)!=(float(row['side_max'])>.05)
            or any(float(row[k+'_p95'])>float(row[k+'_max']) for k in EXTREMA)):
        raise ValueError('Inconsistent Hermite tie.')


def read_study(root,jobs,tags,reference=HERE/'results',*,challenge=None):
    """First and additional splits, then generation. Each block must contain base."""
    if not tags or tags[0]!='base' or len(set(tags))!=len(tags) or len(set(jobs))!=3:
        raise ValueError('Expected three distinct jobs and a unique baseline.')
    first,more,draw = jobs
    codes,events = probe(root)
    result = {k:[] for k in ('scores','claims','charts','ties','draws')}
    def control(name,*axes):
        return {tuple(r[k] for k in ('case',*axes)):r for r in rows(reference/f'landing_{name}.csv')
                if r['tag']=='base' and r.get('policy','hermite')=='hermite'}
    scores = control('scores','split')
    claims = control('claims','split','part')
    charts = control('charts','split','expert')
    boundaries = control('boundary','split')
    draws = control('draws','seed')
    for case,K in CASES.items():
        system = 'ks' if case.startswith('ks') else 'lorenz'
        experts = tuple(map(str,range(K)))
        groups = list(zip((first,more),KS if system=='ks' else LORENZ))
        if challenge and system=='lorenz':
            groups.append(challenge)
        for job,splits in groups:
            path = root/('study'+job)/case
            data = dict(scores=read(path/'scores.csv',split=splits,tag=tags),
                        claims=read(path/'claims.csv',split=splits,part=PARTS,tag=tags),
                        charts=read(path/'charts.csv',split=splits,expert=experts,tag=tags),
                        ties=read(path/'ties.csv',split=splits,tag=tags))
            for (s,t),r in data['scores'].items():
                check_score(r)
                if (int(r['n'])!=SIZE.get(s,20000) or
                        not {'soft','hard','soft_check','noisy_check'}<=r.keys()):
                    raise ValueError('Changed sample count or invalid reconstruction.')
                # A frame with m active charts adds m-1 extra memberships and m(m-1) directions.
                extra = sum(int(data['charts'][s,i,t]['test']) for i in experts)-int(r['n'])
                if not 2*extra<=int(data['claims'][s,'shared',t]['n'])<=K*extra:
                    raise ValueError('Shared directions incompatible with chart supports.')
                tie = data['ties'][s,t]
                check_tie(tie,data['ties'][s,'base'])
                if t=='base' and (system=='ks' or s in LORENZ[0]):
                    # The old reconstruction uses a separate CPU reduction of float32 residuals.
                    compare(r,scores[case,s],'soft hard noisy_check soft_check',2.e-7)
                    compare(tie,boundaries[case,s],' '.join(tie),1.e-9)
                for part in PARTS:
                    a = data['claims'][s,part,t]
                    check_claim(a,data['claims'][s,part,'base'],tie)
                    if t=='base' and (system=='ks' or s in LORENZ[0]+LORENZ[1][:1]):
                        compare(a,claims[case,s,part],' '.join(a),0.)
                    if part=='tie' and t=='base' and (case,s) in events:
                        fx = events[case,s]
                        if fx['n']!=a['n'] or fx['fail']!=a['all_fail']:
                            raise ValueError('Changed oracle starting points.')
                for i in experts:
                    a = data['charts'][s,i,t]
                    check_code(a)
                    compare(a,data['charts'][s,i,'base'],'train test pairs',0.)
                    if t=='base' and (case,s,i) in codes:
                        compare(a,codes[case,s,i],' '.join(a.keys()-{'tag'}),1.e-9)
                    if t=='base' and (system=='ks' or s in LORENZ[0]):
                        old = charts[case,s,i]
                        if [a[k] for k in ('train','test','pairs','bad')]!=[
                                old[k] for k in ('train_support','test_support','test_pairs','test_bad')]:
                            raise ValueError('Changed baseline chart or secant count.')
            for key,items in data.items():
                result[key].extend(dict(case=case,study=job,**r) for r in items.values())
        for seed in ('9301','9302','9303','9304'):
            path = root/('study'+draw)/case/f'{seed}.csv'
            for (t,),r in read(path,tag=tags).items():
                if (r['seed']!=seed or r['name']!=system or int(r['K'])!=K
                        or not {'soft_w1','hard_w1'}<=r.keys()):
                    raise ValueError('Different generation trial.')
                if t=='base':
                    compare(r,draws[case,seed],'soft_w1 hard_w1',1.e-8)
                result['draws'].append(dict(case=case,study=draw,**r))
    return result


def collect(root,dest,reference=HERE/'results'):
    codes,events = probe(root)
    data = read_study(root,JOBS,TAGS,reference)
    dest.mkdir(parents=True,exist_ok=True)
    table(dest/'latent_codes.csv',list(codes.values()))
    table(dest/'latent_tangent.csv',list(events.values()))
    for key,items in data.items():
        table(dest/f'junction_{key}.csv',items)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
