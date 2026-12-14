"""Reconcile secant, interpolant and independent integration checks."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from code_transport_report import JOINED
from regression_report import CASES
from report import HERE,rows,table


def collect(root,dest,reference=HERE/'results'):
    charts = {(r['case'],r['split'],r['expert'],r['tag']):int(r['bad'])
              for r in rows(dest/'joined_charts.csv')}
    checks,events = [],[]
    for case,K in CASES.items():
        data = rows(root/'studyGK'/case/'intersections.csv')
        ks = case.startswith('ks')
        splits = ('standard','bursts') if ks else ('20270321','20270502','20270516','20270523')
        def key(r):
            return r['split'],r['expert'],r['tag']
        index = {key(r):r for r in data}
        expected = set(product(splits,map(str,range(K)),JOINED))
        if len(index)!=len(data) or set(index)!=expected:
            raise ValueError('Invalid intersection grid.')
        for (s,k,t),r in index.items():
            b = index[s,k,'base']
            n,added,repaired,links,starts,line,hermite,both,large,far = [
                int(r[a]) for a in ('bad','added','repaired','links','starts','line',
                                    'hermite','both','larger','spaced')]
            if (n!=charts[case,s,k,t] or n!=int(b['bad'])+added-repaired
                    or not 0<=added<=n or not 0<=repaired<=int(b['bad'])
                    or not 0<=far<=large<=both<=min(line,hermite)
                    or line+hermite-both>starts or starts>links or links!=int(b['links'])):
                raise ValueError('Inconsistent candidate segment counts.')
            if both and not (float(r['distance'])>1.e-5 and float(r['code_gap'])<1.e-9
                             and int(r['first'])+1<int(r['second'])):
                raise ValueError('Missing selected segment pair.')
            checks.append(dict(case=case,**r))
        if ks:
            continue
        log = rows(root/'studyGL'/case/'flow.csv')
        expected = {(s,k,t,p) for (s,k,t),r in index.items() if int(r['both'])
                    for p in ('dense','restart')}
        if len(expected)!=len(log) or expected!={(*key(r),r['solver']) for r in log}:
            raise ValueError('Unpaired ODE checks.')
        for r in log:
            start = index[key(r)]
            if any(r[k]!=start[k] for k in ('first','second')):
                raise ValueError('Different segments in dense evaluation.')
            if not np.isfinite([float(v) for k,v in r.items() if k not in ('tag','solver')]).all():
                raise ValueError('Nonfinite integration.')
            good = (float(r['distance'])>1.e-5 and float(r['code_gap'])<1.e-10 and
                    float(r['decoded'])<1.e-8 and float(r['angle'])>1.e-4 and
                    min(float(r[k]) for k in ('margin_a','margin_b'))>0 and
                    all(1.e-6<float(r[k])<1.-1.e-6 for k in ('u','v')))
            if int(r['valid'])!=good or int(r['both_top'])!=(r['expert']==r['owner_a']==r['owner_b']):
                raise ValueError('Invalid crossing status.')
            if float(r['distance'])>sum(float(r[k]) for k in ('error_a','error_b','decoded'))+1.e-12:
                raise ValueError('Violation of the triangle inequality.')
            events.append(dict(case=case,**r))
    path = rows(root/'studyGM/l8/path.csv')
    example, = [v for v in events if v['case']=='l8' and v['split']=='20270502'
                and v['tag']=='base' and v['solver']=='restart']
    marks = []
    for side,name in [('first','u'),('second','v')]:
        arc = [r for r in path if r['index']==example[side]]
        root_point, = [r for r in arc if int(r['root'])]
        if (len(arc)!=102 or root_point['s']!=example[name] or any(r['owner']!='7' for r in arc)):
            raise ValueError('Changed selected arc.')
        np.testing.assert_allclose([float(r['s']) for r in arc if r['root']=='0'],np.linspace(0,1,101))
        z = np.array([[float(r[k]) for k in ('z1','z2')] for r in arc])
        display = np.array([[float(r[k]) for k in ('a','b')] for r in arc])
        np.testing.assert_allclose(np.linalg.norm(z-z[0],axis=1),
                                   np.linalg.norm(display-display[0],axis=1),atol=1.e-12)
        marks.append(root_point)
    for keys,k in [(('x','y'),'distance'),(('z1','z2'),'code_gap')]:
        a,b = np.array([[float(r[j]) for j in keys] for r in marks])
        np.testing.assert_allclose(np.linalg.norm(a-b),float(example[k]),atol=1.e-12)
    for name,batch in [('intersections',checks),('flow_witness',events),('flow_segments',path)]:
        table(dest/f'{name}.csv',batch)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
