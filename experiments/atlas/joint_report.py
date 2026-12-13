"""Collect the paired measurements. Keep diagnostic gates separate from sampled models."""
import argparse
from pathlib import Path

from report import rows, table


def clean(row):
    for alias,key in [('points','n'),('none_ok','no_expert'),('neighborhood_bad','actual_bad')]:
        if row.pop(alias)!=row[key]:
            raise ValueError(f'Inconsistent {key}.')
    return row


def collect(root,dest):
    main,cycles,transfer,fresh = [],[],[],[]
    for folder in sorted((root/'jointE').iterdir()):
        if not folder.is_dir():
            continue
        samples = rows(folder/'samples.csv')
        scores = rows(folder/'scores.csv')
        for row in scores:
            # For Lorenz each trajectory row repeats the same generation score.
            tag = row['tag']
            if row['name']=='lorenz':
                tag = row['start'] if tag=='base' else f'jointE/{folder.name}/{tag}'
            pair, = {(r['soft_w1'],r['hard_w1']) for r in samples if r['tag']==tag}
            main.append(dict(**clean(row),soft_w1=pair[0],hard_w1=pair[1]))
        for row in rows(folder/'cycle.csv'):
            ref, = [r for r in scores if r['tag']==row['trained']]
            for key in ('no_expert','no_common','n','edges','K'):
                if row[key]!=ref[key]:
                    raise ValueError(f'Experts changed in a gate-only comparison at {key}.')
            if row['tag']=='gate' and row['actual_bad']!=ref['actual_bad']:
                raise ValueError('Reference gate mismatch.')
            cycles.append(clean(row))
        if scores[0]['name']=='lorenz':
            for row in rows(folder/'cycle_20261213.csv'):
                if row['holdout_seed']!='20261213' or row['trained']!='n8':
                    raise ValueError('Unexpected holdout protocol.')
                fresh.append(clean(row))
    for path in sorted((root/'transferE').glob('*.csv')):
        base,test = rows(path)
        if base['name']!=test['name'] or base['no_common']!=test['no_common']:
            raise ValueError(f'Unpaired transfer result {path}')
        transfer.extend([base,test])
    if (len(main),len(cycles),len(transfer),len(fresh))!=(15,60,40,16):
        raise ValueError('Expected five paired models and 20 transfer tasks.')
    dest.mkdir(parents=True,exist_ok=True)
    table(dest/'joint.csv',main)
    table(dest/'cycle_gate.csv',cycles)
    table(dest/'cycle_transfer.csv',transfer)
    table(dest/'cycle_holdout.csv',fresh)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('out'))
    p.add_argument('--dest',type=Path,default=Path('results'))
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
