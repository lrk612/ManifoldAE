"""Validate paired runs and assemble the tables for the chart-order experiment."""
import argparse
import math
from pathlib import Path

from report import HERE,rows,table


MODES = ('none','distance','direction','point')
SLOPES = ('refit','slope','quad','quad_slope')
CASES = dict(lo=(2,1,4096,2000),cylinder=(2,1,4096,100),
             circle=(2,1,5000,8192),sphere=(4,2,5000,9216))


def keyed(batch,keys,expected):
    mapped = {tuple(r[k] for k in keys):r for r in batch}
    if len(batch)!=len(mapped) or set(mapped)!=set(expected):
        raise ValueError(f'Incomplete or duplicate {keys}.')
    return mapped


def same(a,b,fields):
    for k in fields.split():
        if a.get(k,'')!=b.get(k,''):
            raise ValueError(f'Changed {k} in a fixed comparison.')


def collect(root,dest):
    fitted,scores,probes,graphs,extended = [],[],[],[],[]
    for name,(k,d,n,test) in CASES.items():
        sizes = dict(train=n,test=test)
        if name=='lo':
            sizes.update(skipped=1904,val=2000,full=10000)
        for source in ('hidden','input'):
            for seed in ((1,2,3) if name=='lo' and source=='input' else (1,)):
                folder = root/('pairO' if seed==1 else 'repeatO')/f'{name}_{source}{seed}'
                case = dict(name=name,features=source,seed=seed,K=k,d=d)
                fit = rows(folder/'fit.csv')
                for m in (MODES if seed==1 else ['point']):
                    values = [r for r in fit if r['mode']==m]
                    if len(values)!=5 or sum(int(r['chosen']) for r in values)!=1:
                        raise ValueError('Missing frequency choice.')
                fitted.extend(dict(**case,**r) for r in fit)
                specs = {}
                if seed==1:
                    specs.update(eval=MODES,bounded=MODES)
                    if name!='circle':
                        specs['slope'] = SLOPES
                    edges = rows(folder/'edges.csv')
                    edits = keyed(edges,['variant'],[('original',),('filtered',)])
                    old,new = edits['original',],edits['filtered',]
                    if new['changed']=='1':
                        if new['connected']!='1':
                            raise ValueError('Disconnected support.')
                        specs['shortcut'] = ['distance','direction','point']
                        if name in ('lo','cylinder'):
                            specs['shortcut'] += ['quad','quad_slope']
                    else:
                        same(old,new,'far p95 worst length required')
                    graphs.extend(dict(**case,**r) for r in edges)
                    probe = rows(folder/'probe.csv')
                    parts = ['train','test']+(['union'] if name in ('lo','cylinder') else [])
                    expected = [(m,s) for s in parts for m in ('projection','features',*MODES)]
                    index = keyed(probe,['stage','split'],expected+[('reference','train')])
                    same(index['reference','train'],old,'neighbors far p95 worst length required')
                    if any(r['paired']!='1' for r in probe):
                        raise ValueError('Feature transform or gate differs across losses.')
                    probes.extend(dict(**case,**r) for r in probe)
                if source=='input' and d==1:
                    specs['extend'] = ['native']
                    if (folder/'extension.csv').exists():
                        ex = rows(folder/'extension.csv')
                        if len(ex)!=4:
                            raise ValueError('Expected two checks at each end.')
                        extended.extend(dict(**case,**r) for r in ex)
                        if any(int(r['accepted']) for r in ex):
                            specs['extend'] += ['readout','joint']
                    limits = keyed(rows(folder/'extent.csv'),['mode','split'],
                                   [(m,s) for m in specs['extend'] for s in sizes])
                owners,reference = {},{}
                for stage,modes in specs.items():
                    group = rows(folder/(stage+'.csv'))
                    keyed(group,['mode','split'],[(m,s) for m in modes for s in sizes])
                    for row in group:
                        m,s = row['mode'],row['split']
                        if int(row['n'])!=sizes[s]:
                            raise ValueError('Wrong evaluation split.')
                        same(owners.setdefault(s,row),row,'active switches edges A_components U_components')
                        if stage=='eval':
                            reference[m,s] = row
                        if m=='quad_slope' and stage in ('slope','shortcut'):
                            reference['repeated',s] = row
                        if stage=='bounded':
                            same(reference[m,s],row,'neighbors far p95 worst required length U_reversals')
                            if s in ('train','test'):
                                same(index[m,s],row,'neighbors far p95 worst required length')
                        if stage=='extend':
                            q = limits[m,s]
                            same(row,q,'n')
                            row.update(fitted=q['fitted'],outside=q['outside'])
                            if m=='native':
                                if ('repeated',s) in reference:
                                    same(row,reference['repeated',s],
                                         'hard soft far p95 worst required U_reversals')
                                reference[m,s] = row
                            if m=='readout':
                                same(row,reference['native',s],'far p95 worst required U_reversals')
                        if not float(row['soft_check'])<=5.e-5:
                            raise ValueError('Clean Soft mismatch.')
                        if s=='test':
                            if not float(row['noisy_check'])<=5.e-5:
                                raise ValueError('Noisy Soft mismatch.')
                            for key in ('soft_w1','hard_w1'):
                                finite = int(row[key+'_finite'])
                                if bool(row[key])!=(finite==(5000 if name in ('circle','sphere') else 192)):
                                    raise ValueError('Missing or invalid W1.')
                                if row[key] and not math.isfinite(float(row[key])):
                                    raise ValueError('Nonfinite distance.')
                        scores.append(dict(**case,stage=stage,**row))
    trace = rows(root/'pairO/lo_input1/trace.csv')
    if sum(r['endpoint']=='1' for r in trace)!=2:
        raise ValueError('Missing the endpoints of the candidate shortcut.')
    for label,data in [('trace',trace),('fits',fitted),('scores',scores),('neighbors',probes),('graph',graphs),
                       ('extension',extended)]:
        table(dest/f'pair_{label}.csv',data)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=HERE/'out')
    collect(parser.parse_args().root,HERE/'results')
