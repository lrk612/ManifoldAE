"""Check training histories, moving coordinates, fixed readouts and held-out probes."""
import argparse
from collections import defaultdict
import math
from pathlib import Path

from report import HERE,table
from segment_report import KS,LORENZ,FRESH,indexed,read,require,same


CASES = {'ks':4,'l8':8,'l23':23}
EARLY = ('grow','cap','pool','time','near','across','span','limited')
PAIRS = ('grow_none','grow_frame','grow_align')
BOTH = ('across_none','across_frame','across_align')
PROBE = ('grow_none','across_frame','across_align')
GROUPS = [('QB',EARLY,'QC','QD','QE','QE'),('QF',PAIRS,'QH','QI','QJ','QK'),
          ('QG',BOTH,'QL','QN','QO','QP')]


def checkpoints(case):
    labels = ['refined','joint','grow','final']
    if case!='ks':
        labels.insert(1,'risk')
    if case!='l23':
        labels.insert(0,'geo')
    return labels


def check_counts(r,K):
    n,k,inside,lead,wide,far,above = [int(r[f]) for f in
                                     ('n','K','active','owned','locked','far','above')]
    require(1<=int(r['used'])<=k==K and 0<=int(r['shared'])<=n,'Invalid domain size.')
    require(0<=wide<=lead<=inside and 0<=far<=above<=inside and
            0<=int(r['cross'])<=inside and 0<=int(r['top'])<=inside,'Inconsistent collision counts.')
    for m,p in [('median','p90'),('sep50','sep90'),('sep90','worst'),('gap50','gap90')]:
        require(0<=float(r[m])<=float(r[p]),'Invalid quantiles.')


def check_eval(r,K):
    require(int(r['K'])==K and int(r['d'])==2,'Changed bottleneck.')
    require(all(0<=float(r[f])<1.e-5 for f in ('soft_check','noisy_check')),'Mixture mismatch.')
    n,valid,failed,out,bad = [int(r[k]) for k in ('n','valid','failed','outside','inaccurate')]
    require(max(out,bad)<=failed<=min(2*valid,out+bad) and
            int(r['brackets'])==valid+int(r['interrupted']),'Invalid seam counts.')
    require(0<=int(r['uncovered'])<=int(r['bad_top'])<=min(n,int(r['bad_member']))
            and int(r['support'])==n+int(r['overlap']),'Invalid coverage counts.')
    require(float(r['worst_member'])>=float(r['worst_top']) and float(r['eq_error'])<1.e-8,
            'Invalid worst point or tie.')


def collect(root,dest):
    result = defaultdict(list)
    def add(key,case,r):
        for field,value in r.items():
            if field not in ('tag','split','mode','name','stage'):
                require(math.isfinite(float(value)),f'Nonfinite {key} {field}.')
        result[key].append(dict(case=case,**r))
    for case,K in CASES.items():
        train = {}
        scores = {}
        splits = KS if case=='ks' else LORENZ+FRESH
        for job,tags in [('QA',checkpoints(case)),('QB',EARLY),('QF',PAIRS),('QG',BOTH)]:
            name = 'history' if job=='QA' else 'train'
            rows = read(root,job,case,name)
            index = indexed(rows,('tag',),[(t,) for t in tags])
            charts = read(root,job,case,'charts')
            indexed(charts,('tag','expert'),[(t,str(k)) for t in tags for k in range(K)])
            for t in tags:
                r = index[t,]
                check_counts(r,K)
                require(int(r['n'])==(31302 if case=='ks' else 32000),'Changed training set.')
                for key,src in [('active','inside'),('owned','owned')]:
                    require(sum(int(u[src]) for u in charts if u['tag']==t)==int(r[key]),
                            'Mismatched per-chart counts.')
                if job=='QA':
                    train['ref_'+t] = r
                else:
                    train[t] = r
                add(name if job in ('QA','QB') else 'refined',case,r)
                for chart in charts:
                    if chart['tag']==t:
                        add('charts',case,dict(stage='history' if job=='QA' else 'fit',**chart))
            if job in ('QF','QG'):
                frame,aligned = (index[t,] for t in tags[1:])
                same(frame,aligned,('pairs','anchors','frame','aligned'))
                require(float(frame['aligned'])<=float(frame['frame']),'Invalid pairing distance.')
                sweeps = read(root,job,case,'sweeps')
                for t in tags:
                    path = [r for r in sweeps if r['tag']==t]
                    require([int(r['iteration']) for r in path]==list(range(len(path))) and
                            path[-1]['remaining']==index[t,]['remaining'],'Invalid projection history.')
                    for r in path:
                        add('sweeps',case,r)
        same(train['ref_grow'],train['grow'],train['grow'].keys())
        same(train['ref_final'],train['grow_none'],[f for f in train['ref_final'] if f!='tag'])
        require(float(train['grow_none']['deviation'])==0.,'Baseline weights changed.')
        for job,tags,first,second,g1,g2 in GROUPS:
            for split in splits:
                run = second if split in FRESH else first
                data = read(root,run,case,split)
                indexed(data,('tag','split'),[(t,split) for t in tags])
                for r in data:
                    check_counts(r,K)
                    check_eval(r,K)
                    require(r['changes']==r['switches'],'Different frame labels.')
                    scores[split,r['tag']] = r
                    add('held',case,r)
            for seed in range(9501,9505):
                data = read(root,g1 if seed<9503 else g2,case,str(seed))
                indexed(data,('tag','seed'),[(t,str(seed)) for t in tags])
                for r in data:
                    require(int(r['K'])==K and r['name']==('ks' if case=='ks' else 'lorenz')
                            and min(float(r[k]) for k in ('hard_w1','soft_w1'))>=0.,'Invalid sample.')
                    add('samples',case,r)
        for job,tags in [('QT',PAIRS),('QU',BOTH)]:
            # A replay with roundoff differences carries its own matched standard projection.
            prefix = job
            if job=='QT' and case in ('l8','l23'):
                rerun = 'QV' if case=='l8' else 'QW'
                if (root/f'study{rerun}'/case/'repair.csv').is_file():
                    prefix = rerun
            repair = read(root,prefix,case,'repair')
            indexed(repair,('tag',),[(t,) for t in tags])
            extra = []
            for r in repair:
                r.setdefault('delta','0.0')
                if float(r['delta'])>0:
                    extra.extend((r['tag'],s,'standard') for s in splits)
                else:
                    same(dict(remaining=r['old_left']),train[r['tag']],['remaining'])
                add('repair',case,r)
            data = read(root,prefix,case,'readout')
            grid = [(t,s,m) for t in tags for s in splits for m in ('raw','dual')]
            lookup = indexed(data,('tag','split','mode'),grid+extra)
            for t in tags:
                for split in splits:
                    ref = scores[split,t]
                    for mode in ('raw','standard','dual'):
                        r = lookup.get((t,split,mode),ref)
                        same(ref,r,('switches','valid','interrupted','overlap','support'))
                        check_eval(r,K)
                        keys = [key for key in lookup[t,split,'raw']
                                if key not in ('gained_overlap','lost_overlap','mode')]
                        add('readout',case,dict(mode=mode,**{key:r[key] for key in keys}))
        probe = read(root,'QR',case,'probe')
        if case!='ks':
            probe += read(root,'QS',case,'probe')
        indexed(probe,('split','tag'),[(s,t) for s in (('bursts',) if case=='ks' else splits) for t in PROBE])
        for r in probe:
            ref = scores[r['split'],r['tag']]
            require(r['starts']==ref['active'] and 0<int(r['confirmed'])<=int(r['starts']),
                    'Wrong intersection population.')
            require(all(0<=int(r[f])<=int(r['confirmed']) for f in ('normal','owned','p1_visible','retained')),
                    'Invalid projection counts.')
            add('probe',case,r)
        controls = read(root,'QZ',case,'matched')
        if case!='ks':
            controls += read(root,'QZB',case,'matched')
        control = indexed(controls,('split','tag'),[(r['split'],r['tag']) for r in probe])
        for ref in probe:
            r = control[ref['split'],ref['tag']]
            same(ref,r,('starts','confirmed','retained','normal','owned'))
            n = int(r['matched'])
            require(0<n<=2*int(r['confirmed']) and float(r['relative_max'])<=.100001
                    and all(0<=int(r[f])<=n for f in ('case_low','control_low','smaller','low_both')),
                    'Invalid distance-matched controls.')
            keep = {key:value for key,value in r.items() if key not in ref or key in ('tag','split')}
            add('matched',case,keep)
    for key,data in result.items():
        table(dest/f'corridor_{key}.csv',data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    collect(p.parse_args().root,HERE/'results')
