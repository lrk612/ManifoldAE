"""Join the fixed-MoE controls and standalone runs. No models are read here."""
import argparse
from pathlib import Path

from report import HERE,rows,table


def collect(root,dest):
    frequency,scores,domains,soft = [],[],[],[]
    for name in ('circle','cylinder','lo'):
        parts = {'test','full','skipped'} if name=='lo' else {'test'}
        for seed in (1,2,3):
            tag = f'{name}{seed}'
            for variant,fit,check in [('distilled','trainK','evalK'),('direct','directK','checkK')]:
                freq = rows(root/fit/tag/'frequency.csv')
                chosen, = (r for r in freq if int(r['chosen']))
                limit = 1.02*min(float(r['validation']) for r in freq)
                if len(freq)!=5 or int(chosen['freq'])!=min(int(r['freq']) for r in freq
                                                           if float(r['validation'])<=limit):
                    raise ValueError(f'Bad frequency choice for {tag}.')
                frequency.extend(dict(name=name,seed=seed,variant=variant,**r) for r in freq)
                folder = root/check/tag
                metrics = rows(folder/'scores.csv')
                detail = rows(folder/'audit.csv')
                audit = rows((root/'routeK'/tag if variant=='distilled' else folder)/'routing.csv')
                if any(r['name']!=name or int(r['seed'])!=seed for r in metrics+detail+audit):
                    raise ValueError(f'Mismatch for {tag}.')
                if {r['split'] for r in metrics}!=parts or len(metrics)!=len(parts):
                    raise ValueError(f'Missing evaluation for {tag}.')
                if {int(r['expert']) for r in detail}!={0,1} or len(detail)!=2:
                    raise ValueError(f'Missing domain for {tag}.')
                for r in detail:
                    n = int(r['n'])
                    if int(r['pairs'])!=n*(n-1)//2:
                        raise ValueError('Incomplete pair audit.')
                domains.extend(dict(variant=variant,**r) for r in detail)
                scores.extend(dict(variant=variant,**r) for r in metrics)
                for r in audit:
                    key = 'reference' if r.get('encoder')=='ref' else variant
                    soft.append(dict(variant=key,**r))
        controls = rows(root/'evalK'/(name+'C')/'scores.csv')
        if len({(r['encoder'],r['decoder'],r['split']) for r in controls})!=6*len(parts):
            raise ValueError(f'Incomplete substitutions for {name}.')
        scores.extend(dict(variant='control',**r) for r in controls)
    transfer = rows(root/'probeK'/'transfer.csv')
    if len(soft)!=27 or len(transfer)!=17:
        raise ValueError('Missing derivative tests.')
    for r in scores:
        if (float(r['soft_check'])>1.e-5 or
                not 0<=int(r.get('fail') or 0)<=int(r['switches'])):
            raise ValueError('Invalid inference or switch statistics.')
    if any(float(r['product_max'])>1.e-8 for r in soft+transfer):
        raise ValueError('Product rule residual exceeded tolerance.')
    for r in transfer:
        if int(r['soft_bad'])!=int(r['branch_bad'])+int(r['added'])-int(r['removed']):
            raise ValueError('Invalid decomposition.')
    for key,data in [('frequency',frequency),('scores',scores),('domains',domains),
                     ('tangent',soft),('transfer',transfer)]:
        table(dest/('compact_'+key+'.csv'),data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    collect(p.parse_args().root,HERE/'results')
