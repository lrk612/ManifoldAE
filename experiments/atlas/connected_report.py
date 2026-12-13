"""Collect connected-domain, calibration and capacity controls from the paired runs."""
import argparse
from pathlib import Path

from joint_report import clean
from report import rows, table, NAMES


def collect(root,dest):
    scores,paths,feasible,generation,floor = [],[],[],[],[]
    runs = ('3','0','1','2','ks')
    for key in runs:
        folder = root/'fitF'/key
        labels = {r['tag']:r for r in rows(folder/'labels.csv')}
        fresh = {} if key=='ks' else {r['tag']:r for r in rows(folder/'fresh.csv')}
        sample = rows(folder/'samples.csv')
        metrics = rows(folder/'paths.csv')
        paths.extend(metrics)
        feasible.extend(rows(folder/'feasible.csv'))
        for row in rows(folder/'scores.csv'):
            tag = row['tag']
            record = clean(row)
            for margin,col in [('0.0','off_main'),('0.5','candidate_off_main')]:
                value, = [r['off_main'] for r in metrics
                          if (r['tag'],r['degree'],r['margin'])==(tag,'8',margin)]
                record[col] = value
            if not tag.startswith('base'):
                record.update(labels[tag])
            if key!='ks':
                other = fresh[tag]
                if other['holdout_seed']!='20261214' or other['K']!=record['K']:
                    raise ValueError('Unexpected holdout or expert count.')
                for col in ('holdout_seed','n','actual_bad','owner_bad','switches','both','hard','soft'):
                    record['fresh_'+col] = other[col]
            if not tag.endswith('_bounded'):
                model = tag if key=='ks' else (row['start'] if tag=='base' else f'fitF/{key}/{tag}')
                pair, = {(r['soft_w1'],r['hard_w1']) for r in sample if r['tag']==model}
                record['uncalibrated_soft_w1'],record['uncalibrated_hard_w1'] = pair
            scores.append(record)
    for key in (*NAMES,*runs):
        plain,ev = rows(root/'evF'/key/'generation.csv')
        if (plain['mode'],ev['mode'])!=('plain','evidence') or any(
                plain[k]!=ev[k] for k in ('ts','name','K','start')):
            raise ValueError(f'Unpaired calibration at {key}.')
        generation.extend([plain,ev])
    switch = rows(root/'evF/ks/switch.csv')
    for row in generation:
        if row['name']=='ks':
            ref, = [r for r in switch if r['adapter']==r['gate']==row['mode']
                    and r['ts']==row['ts'] and r['seed']=='20261129']
            if any(abs(float(row[k])-float(ref[k]))>1e-5 for k in ('soft_w1','hard_w1')):
                raise ValueError('KS replication failed.')
    for path in sorted((root/'kernelF').glob('*.csv')):
        floor.extend(rows(path))
    if tuple(map(len,(scores,paths,feasible,generation,floor)))!=(40,220,55,20,450):
        raise ValueError('Incomplete set of experiments.')
    for r in switch:
        r['calibration_ts'] = '' if r['adapter']=='off' else r['local']
    native = rows(root/'evF/ks/native.csv')
    for r in native:
        r['calibration_ts'] = r['native']
    if len(switch)!=30*len({r['ts'] for r in switch}) or len(native)!=10 or any(
            r['exact']!='1' for r in feasible):
        raise ValueError('Check sampling grid or search limits.')
    dest.mkdir(parents=True,exist_ok=True)
    for name,data in [('connected',scores),('path_audit',paths),('connected_bound',feasible),
                      ('evidence',generation),('ks_switch',switch+native),('kernel_floor',floor)]:
        table(dest/f'{name}.csv',data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('out'))
    p.add_argument('--dest',type=Path,default=Path('results'))
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
