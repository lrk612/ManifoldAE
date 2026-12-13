"""Join fixed-gate experiments while checking the shared models and switch sets."""
import argparse
from pathlib import Path

from report import rows, table


def measurements(folder):
    samples = rows(folder/'samples.csv')
    charts = rows(folder/'charts.csv')
    for r in rows(folder/'tests.csv'):
        key = r['tag']
        same = [a for a in charts if a['tag']==key]
        if len(same)!=int(r['K']) or sum(int(a['accepted']) for a in same)!=int(r['accepted']):
            raise ValueError('Admission checks disagree.')
        keep = ('name','K','tag','split','start','n','hard','soft','owner_bad','actual_bad',
                'unsupported','no_common','actual_max','switches','both','accepted')
        record = {k:r[k] for k in keep}
        record.update(max_train=max(float(a['max_error']) for a in same if a['max_error']),
                      max_secant=max(float(a['max_secant']) for a in same if a['max_secant']))
        record.update({k:v for k,v in r.items() if k.endswith(('_p95','_max'))})
        if not key.endswith('_bounded') and r['split']=='standard':
            tag = key
            if r['name']=='lorenz':
                tag = r['start'] if key=='start' else '/'.join((folder.parent.name,folder.name,key))
            pair, = {(a['soft_w1'],a['hard_w1']) for a in samples if a['tag']==tag}
            record.update(soft_w1=pair[0],hard_w1=pair[1])
        yield record


def repeats(root,records,pairs):
    for seed in range(1,6):
        if seed==1:
            source = [r for r in records if r['name']=='ks']
            checks = [r for r in pairs if r['name']=='ks']
        else:
            folder = root/'repG'/str(seed)
            source = list(measurements(folder))
            checks = rows(folder/'pairs.csv')
            extra = root/'combinedG'/f's{seed}'
            source.extend(dict(r,tag='combined') for r in measurements(extra) if r['tag']=='clean')
            checks.extend(dict(r,tag='combined') for r in rows(extra/'pairs.csv'))
        for key in ('bridge','normal','combined'):
            item, = [r for r in source if r['tag']==key]
            data = [r for r in checks if r['tag']==key]
            origin = 'normalG/ks/normal' if seed==1 else f'repG/{seed}/normal'
            if len(data)!=4 or item['start']!=(origin if key=='combined' else 'fitF/ks/grow'):
                raise ValueError('Unexpected KS replicate.')
            rec = dict(seed=seed,tag=key)
            for col in ('accepted','max_train','max_secant','hard','soft','actual_bad','switches','both',
                        'gap_max','transition_c1_p95','transition_c1_max','cycle_jac_p95','soft_w1','hard_w1'):
                rec[col] = item[col]
            for col in ('train_errors','test_errors','train_bad','test_bad','cross_bad'):
                rec[col] = sum(int(r[col]) for r in data)
            for col in ('train_rho','test_rho','cross_rho'):
                rec[col] = max(float(r[col]) for r in data if r[col])
            yield rec


def collect(root,dest):
    records,pairs,sweeps,examples,shift = [],[],[],[],[]
    for key in ('ks','3','0','1','2'):
        lookup = {}
        for stage in ('guardG','projectG','normalG','combinedG'):
            folder = root/stage/key
            for row in measurements(folder):
                tag,split = row['tag'],row['split']
                if tag=='start' and stage!='guardG':
                    ref = {'projectG':'bridge','normalG':'start','combinedG':'normal'}
                    source = lookup[ref[stage],split]
                    for k in ('switches','both','actual_bad','accepted','hard','transition_c1_p95'):
                        if abs(float(source[k])-float(row[k]))>1.e-5:
                            raise ValueError(f'Different starting measurements at {stage}/{key}/{k}.')
                    continue
                if stage=='combinedG':
                    row['tag'] = tag = 'combined'
                if not tag.endswith('_bounded') and tag!='start':
                    if row['switches']!=lookup['start',split]['switches']:
                        raise ValueError('A fixed gate changed switches.')
                lookup[tag,split] = row
                records.append(row)
            if stage!='guardG' or key=='3':
                for r in rows(folder/'pairs.csv'):
                    if stage=='combinedG':
                        r['tag'] = 'combined'
                    pairs.append(r)
        sub = root/'projectG'/key
        sweeps.extend(dict(seed=1,**r) for r in rows(sub/'sweeps.csv'))
        example, = rows(sub/'worst.csv')
        largest = max(float(r['cross_rho'] or 0.) for r in pairs
                      if r['tag']=='clean' and r['K']==example['K'])
        if abs(largest-float(example['rho']))>1.e-6:
            raise ValueError('Independent secant check disagrees.')
        examples.append(example)
    for folder in sorted((root/'combinedG').glob('*/sweeps.csv')):
        name = folder.parent.name
        seed = int(name[1:]) if name.startswith('s') else 1
        for r in rows(folder):
            if r['tag']=='clean':
                sweeps.append(dict(r,seed=seed,tag='combined'))
    for path in sorted((root/'shiftG').glob('*.csv')):
        shift.extend(rows(path))
    if (len(records),len(pairs),len(examples),len(shift))!=(169,538,5,129):
        raise ValueError('Incomplete evaluation grid.')
    trials = list(repeats(root,records,pairs))
    suffix = rows(root/'combinedG/suffix.csv')
    paths = rows(root/'combinedG/suffix_paths.csv')
    if len(suffix)!=5 or len(paths)!=4:
        raise ValueError('Missing KS suffix evaluation.')
    dest.mkdir(exist_ok=True,parents=True)
    for name,data in [('guard',records),('held_pairs',pairs),('projection',sweeps),
                      ('worst_cross',examples),('subspace_shift',shift),('ks_repeats',trials),
                      ('ks_suffix',suffix),('ks_suffix_paths',paths)]:
        table(dest/f'{name}.csv',data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('out'))
    p.add_argument('--dest',type=Path,default=Path('results'))
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
