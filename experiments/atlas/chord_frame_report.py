"""Audit coordinate chords, keeping failures of the native precision diagnostic visible."""
import argparse
from pathlib import Path

from domain_report import compare
from regression_report import CASES,check_score
from report import HERE,rows,table
from scale_report import gather,read


TAGS = ('base','chord','chord_cov','chord_c1')
FIT = {'noise_cov':'chord_cov','tangent':'chord_c1'}


def controls(data,reference):
    for key,extra in [('scores',()),('charts',('expert',)),('boundary',('policy',)),('draws',())]:
        axes = ('case','seed' if key=='draws' else 'split',*extra)
        def index(r):
            return tuple(r[k] for k in axes)
        refs = {index(r):r for r in rows(reference/f'scale_{key}.csv')
                if r['tag']=='base' and r.get('seed','9201') in ('9201','9202')}
        for r in data[key]:
            if r['tag']=='base':
                ref = refs.pop(index(r))
                if ref.keys()!=r.keys():
                    raise ValueError('Different schema for the paired control.')
                compare({k:str(v) for k,v in r.items()},ref,' '.join(r.keys()-{'study'}),1.e-9)
        if refs:
            raise ValueError('Missing coordinate controls.')


def fits(root,charts):
    steps,fit = [],[]
    support = {(r['case'],r['expert']):r for r in charts if r['tag']=='chord'}
    for case,K in CASES.items():
        experts = tuple(map(str,range(K)))
        info = dict(case=case,study='BU',name='ks' if case.startswith('ks') else 'lorenz',K=K,d=2)
        for suffix in ('fit','step'):
            f = case+'_'+suffix+'.csv'
            if (root/'studyBQ'/f).read_bytes()!=(root/'studyBU'/f).read_bytes():
                raise ValueError('The precision audit must not refit a different model.')
        stats = read(root/'studyBU'/(case+'_step.csv'),expert=experts)
        log = read(root/'studyBU'/(case+'_fit.csv'),tag=FIT,expert=experts)
        for i in experts:
            s = stats[i,]
            q = support[case,i]
            compare(s,dict(n=q['train_support'],selected_max=q['max_train'],selected_rho=q['train_rho']),
                    'n selected_max selected_rho',1.e-8)
            if (float(s['spacing'])<=0 or float(s['alpha']) not in {0.,*[2.**-j for j in range(11)]}
                    or (float(s['alpha'])==1.)!=(float(s['full_max'])<=.05 and float(s['full_rho'])<1.)):
                raise ValueError('Incorrect chord step or spacing.')
            steps.append(dict(**info,**s))
            for key,tag in FIT.items():
                r = log[key,i]
                compare(r,log['noise_cov',i],'n expanded centers switches before explained p05 jet_points jet_c0 jet_c1',0.)
                if (r['n']!=s['n'] or not 0<int(r['centers'])<=min(64,int(s['n']))
                        or int(r['expanded'])<int(s['n']) or int(r['jet_points'])!=2*int(r['switches'])
                        or float(r['alpha'])>1.):
                    raise ValueError('Inconsistent paired inverse fit.')
                fit.append(dict(**info,**{**r,'tag':tag}))
    return steps,fit


def precision(root,scores):
    # Both evaluations also run the same independent double-precision probes.
    out = []
    for case in CASES:
        for high,low in [('BU','BQ'),('BV','BR')]:
            a,b = (root/('study'+study)/case for study in (high,low))
            for file in ('charts.csv','boundary.csv'):
                if (a/file).read_bytes()!=(b/file).read_bytes():
                    raise ValueError(f'Changed double-precision reference in {file}.')
            batch = [r for r in scores if r['study']==high and r['case']==case]
            splits = {r['split'] for r in batch}
            native = read(b/'scores.csv',split=splits,tag=TAGS)
            sides = read(a/'boundary.csv',split=splits,tag=TAGS,policy=('line','hermite'))
            for r in batch:
                key = r['split'],r['tag']
                ref = sides[(*key,'line')]
                old = native[key]
                check_score(old)
                compare(old,r,'name K d n edges switches fixed retained fail',0.)
                diff = {}
                for label,q in [('native',old),('precise',r)]:
                    for k in ('side_max','gap_max'):
                        diff[label+'_'+k] = abs(float(q[k])-float(ref[k]))
                    diff[label+'_rejected'] = int(max(diff[label+'_'+k] for k in ('side_max','gap_max'))>2.e-7)
                    diff[label+'_c1'] = q['transition_c1_max']
                if diff['precise_rejected']:
                    raise ValueError('Unresolved chord precision error.')
                out.append(dict(case=case,study=low,paired=high,split=key[0],tag=key[1],**diff))
    return out


def collect(root,dest,reference=HERE/'results'):
    data = gather(root,TAGS,chord=True)
    controls(data,reference)
    data['step'],data['fit'] = fits(root,data['charts'])
    data['precision'] = precision(root,data['scores'])
    dest.mkdir(parents=True,exist_ok=True)
    for key,batch in data.items():
        table(dest/f'chord_{key}.csv',batch)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--reference',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest,cfg.reference)
