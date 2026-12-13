"""Join matched readout and router results without counting repeated baselines twice."""
import argparse
from pathlib import Path

from report import HERE,rows,table

CASES = ('ks','ks_d','l8','l22','l23','l30')
ROUTED = ('ks','ks_d','l8','l23')


def aggregate(records):
    out = {}
    for split in ('train','test','cross'):
        for k in ('pairs','bad','flat'):
            key = split+'_'+k
            out[key] = sum(int(r[key]) for r in records)
        key = split+'_rho'
        out[key] = max((float(r[key]) for r in records if r[key]),default=None)
    for key in ('train_errors','test_errors'):
        out[key] = sum(int(r[key]) for r in records)
    return out


def key(r):
    return r['case'],r['split'],r['tag']


def collect(root,dest):
    metrics,probes,tracks,fits,pools,selection,charts = [],[],[],[],[],[],[]
    for case in CASES:
        def records(folder,file):
            return [dict(case=case,**r) for r in rows(root/folder/case/(file+'.csv'))]
        fits.extend(records('fitL','fit'))
        pools.extend(records('poolL','pool'))
        if case.startswith('l'):
            tracks.extend(records('trackL','tracks'))
        settings = [('fitL',6),('poolL',3)]
        if case in ROUTED:
            settings.extend([('cycleL',4),('selectL',2),('tailL',3)])
            selected = records('selectL','selection')
            if sum(int(s['selected']) for s in selected)!=1:
                raise ValueError('No unique selection.')
            selection.extend(selected)
        for group,count in settings:
            tests = records(group,'tests')
            pairs = records(group,'pairs')
            samples = {r['tag']:r for r in records(group,'samples')}
            if len(tests)!=count*len(set(q['split'] for q in tests)):
                raise ValueError('Incomplete paired evaluation.')
            for r in tests:
                if r['tag']=='base' and group=='selectL':
                    continue
                tag = r['tag']
                detail = [q for q in pairs if key(q)==key(r)]
                if {int(q['expert']) for q in detail}!=set(range(int(r['K']))):
                    raise ValueError('Missing chart statistics.')
                if r.get('soft_check') and float(r['soft_check'])>5.e-5:
                    raise ValueError('Soft inference mismatch.')
                if group in ('fitL','poolL') and (r['fixed']!=r['retained'] or int(r['added'])):
                    raise ValueError('A readout changed the partition.')
                scores = {k:samples[tag][k] for k in ('soft_w1','hard_w1')}
                fail = int(r['switches'])-int(r['both'])
                if fail<0 or fail!=int(r['retained'])-int(r['retained_ok'])+int(r['added'])-int(r['added_ok']):
                    raise ValueError('Inconsistent switch accounting.')
                metric = dict(**r,fail=fail,**aggregate(detail),**scores)
                prior = [q for q in metrics if key(q)==key(metric)]
                if prior:
                    if tag!='base' or any(prior[0][k]!=metric[k] for k in
                        ('n','switches','fail','owner_bad','test_bad','cross_bad')):
                        raise ValueError('Reference evaluations disagree.')
                    if group=='cycleL':
                        prior[0].update({k:r[k] for k in ('components','off_main','train_changed')})
                    continue
                metrics.append(metric)
                # Keep the per-chart support denominators after re-routing.
                if tag in ('base','bounded','margin','metric','guarded','logcost','capcost'):
                    charts.extend(detail)
            if group=='cycleL':
                continue
            for r in records(group,'routing' if group in ('selectL','tailL') else 'probe'):
                if float(r['jvp_check'])>1.e-8:
                    raise ValueError('Derivative mismatch.')
                if int(r['branch_bad'])+int(r['added'])-int(r['removed'])!=int(r['soft_bad']):
                    raise ValueError('Invalid product decomposition.')
                prior = [q for q in probes if key(q)==key(r) and q['basis']==r['basis']]
                if prior:
                    if any(prior[0][k]!=r[k] for k in ('n','soft_bad','branch_bad')):
                        raise ValueError('Duplicate derivative measurements disagree.')
                else:
                    probes.append(r)
    for r in metrics:
        if r['case'].startswith('l') and r['tag']=='base' and r['split']!='20261221':
            group = [q for q in tracks if q['case']==r['case'] and q['seed']==r['split']]
            for a,b,mult in [('test_incidence','test_bad',2),('cross_incidence','cross_bad',1),
                             ('switches','switches',1),('fail','fail',1),('owner_bad','owner_bad',1)]:
                if len(group)!=10 or sum(int(z[a]) for z in group)!=mult*int(r[b]):
                    raise ValueError(f'Unmatched Lorenz tracks at {key(r)}, {a}.')
    if {key(r) for r in metrics}!={key(r) for r in probes}:
        raise ValueError('No tangent test for one or more models.')
    mesh = [r for name in ('circle','sphere','torus','mobius','klein')
            for r in rows(root/'meshL'/name/'mesh.csv')]
    if len(mesh)!=20 or len(metrics)!=186 or len(probes)!=372:
        raise ValueError(f'Incomplete controls {len(mesh)}, {len(metrics)}.')
    for label,data in [('fit',fits),('pool',pools),('selection',selection),('scores',metrics),
                       ('tangent',probes),('charts',charts),('tracks',tracks),('mesh',mesh)]:
        table(dest/('readout_'+label+'.csv'),data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    collect(p.parse_args().root,HERE/'results')
