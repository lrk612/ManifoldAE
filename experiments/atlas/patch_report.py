"""Collect matched chart, generation and residual checks without reading weights."""
import argparse
from pathlib import Path

from report import HERE,rows,table


def collect(root,dest):
    configs,details,direct,audits,traces = [],[],[],[],[]
    for group in ('runJ','regularJ','repeatsJ'):
        for path in sorted((root/group).glob('*/config.csv')):
            folder = path.parent
            cfg, = rows(path)
            tag = f'{group}/{folder.name}'
            cfg.setdefault('regular',0)
            configs.append(dict(tag=tag,**cfg))
            values = rows(folder/'scores.csv')
            for r in values:
                if r['tag']!=tag or r['name']!=cfg['name'] or float(r['soft_check'])>1e-5:
                    raise ValueError(f'Inconsistent scores for {tag}')
                if not 0<=int(r['fail'] or 0)<=int(r['switches']):
                    raise ValueError(f'Invalid switch count for {tag}')
            details.extend(values)
            if (folder/'direct.csv').exists():
                direct.extend(rows(folder/'direct.csv'))
            if (folder/'audit.csv').exists():
                audit = rows(folder/'audit.csv')
                for row in audit:
                    n = int(row['n'])
                    if int(row['pairs'])!=n*(n-1)//2:
                        raise ValueError('Missing or duplicate observations in pair audit.')
                audits.extend(audit)
                if group=='regularJ' and folder.name==cfg['name']:
                    traces.extend(dict(name=cfg['name'],**v) for v in rows(folder/'trace.csv'))
    residuals = [r for p in sorted((root/'seamJ').glob('*.csv')) for r in rows(p)]
    for r in residuals:
        if not 0<=int(r['convex_fail'])<=int(r['common_fail'])<=int(r['fail'])<=int(r['switches']):
            raise ValueError('Inconsistent decomposition of switch failures.')
    table(dest/'seam_residual.csv',residuals)
    table(dest/'patch_config.csv',configs)
    table(dest/'patch_scores.csv',details)
    table(dest/'patch_direct.csv',direct)
    table(dest/'patch_domains.csv',audits)
    table(dest/'patch_traces.csv',traces)
    for key in ('density','tail'):
        values = [r for p in sorted((root/'tailJ').glob('*/'+key+'.csv')) for r in rows(p)]
        table(dest/('patch_'+key+'.csv'),values)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    collect(p.parse_args().root,HERE/'results')
