"""Collect paired, fixed-domain coordinate updates and check their denominators."""
import argparse
from pathlib import Path

from report import HERE,NAMES,rows,table
from readout_report import aggregate


def check_score(row):
    for key in ('noisy_check','soft_check'):
        if key in row and not float(row[key])<=5.e-5:
            raise ValueError('Explicit mixture check failed: '+key)
    if 'jvp_check' in row:
        if not float(row['jvp_check'])<=1.e-8:
            raise ValueError('Soft differential check failed.')
        if int(row['soft_bad'])!=int(row['fixed_bad'])+int(row['added'])-int(row['removed']):
            raise ValueError('Inconsistent derivative counts.')


def paired(group,expected,columns):
    if len(group)!=len(expected) or {r['tag'] for r in group}!=set(expected):
        raise ValueError(f'Expected a comparison for {expected}.')
    for r in group:
        if any(group[0][k]!=r[k] for k in columns):
            raise ValueError('Changed denominator in '+str(columns))
        check_score(r)


def collect(src,dest):
    scores,probes,pairs,steps = [],[],[],[]
    mesh,overlap,transfer,guards = [],[],[],[]
    for case in ('ks','ks_d','l8','l23'):
        fixed,counts = {},{}
        for folder,tags in [('stepM',('base','step','safe')),('dampingM',('base','before','after'))]:
            root = src/folder/case
            tests = rows(root/'tests.csv')
            detail = rows(root/'pairs.csv')
            strength = rows(root/'strength.csv')
            tangents = rows(root/'tangent.csv')
            w1 = {r['tag']:r for r in rows(root/'samples.csv')}
            K = int(tests[0]['K'])
            if len(tests)!=9 or len(tangents)!=18 or len(detail)!=9*K or set(w1)!=set(tags):
                raise ValueError('Incomplete results in '+str(root))
            for r in strength:
                if float(r['selected_max'])>.05 or float(r['selected_rho'])>=1.:
                    raise ValueError('Training guard failed.')
                steps.append(dict(case=case,**{'tag':'safe',**r}))
            splits = ('standard','bursts','val_bursts') if case.startswith('ks') else ('20261220','20261222','20261223')
            for split in splits:
                batch = [r for r in tests if r['split']==split]
                paired(batch,tags,['K','n','edges','fixed','switches','retained'])
                for basis in ('trajectory','pca32'):
                    block = [r for r in tangents if r['split']==split and r['basis']==basis]
                    paired(block,tags,['n','directions','overlap','sites'])
                    probes.extend(dict(case=case,**r) for r in block if folder=='stepM' or r['tag']!='base')
                for r in batch:
                    tag = r['tag']
                    if r['fixed']!=r['retained'] or int(r['added']) or int(r['fail'])!=int(r['switches'])-int(r['both']):
                        raise ValueError('Inconsistent fixed-domain result.')
                    group = [s for s in detail if s['split']==split and s['tag']==tag]
                    if sorted(int(s['expert']) for s in group)!=list(range(K)):
                        raise ValueError('Missing expert.')
                    den = [(s['train_pairs'],s['test_pairs'],s['cross_pairs']) for s in group]
                    if counts.setdefault(split,den)!=den:
                        raise ValueError('Candidate regions changed.')
                    row = dict(case=case,**r,**aggregate(group),
                               **{k:w1[tag][k] for k in ('hard_w1','soft_w1')})
                    if tag!='step' and (row['train_bad'] or row['train_errors'] or int(r['accepted'])!=K):
                        raise ValueError('Screened update failed the training audit.')
                    if tag=='base':
                        if split in fixed:
                            if any(fixed[split][k]!=row[k] for k in ('test_bad','cross_bad','owner_bad','switches','fail')):
                                raise ValueError('Reference changed between jobs.')
                            continue
                        fixed[split] = row
                    scores.append(row)
                    pairs.extend(dict(case=case,**s) for s in group)

    for seed in (1,4,5,6,7):
        for name in NAMES if seed<6 else ('klein',):
            folder = (src/'gridM' if seed==1 else src/'crossM'/str(seed))/name
            baseline = rows(folder/'mesh.csv')
            tests = rows(src/'overM'/str(seed)/(name+'.csv'))
            paired(baseline,('base','step','safe'),['K','edges','n','sites','directions','overlap_sites'])
            paired(tests,('base','safe'),['triple_groups','triple_points','ordered_pairs','ordered_triples'])
            for t in tests:
                if (int(t['ordered_triples'])==0)!=(not t['triple_c1_max'] and not t['cocycle_max']):
                    raise ValueError('Missing triple results.')
            mesh.extend(dict(seed=seed,**r) for r in baseline)
            overlap.extend(tests)
            log = rows(folder/'strength.csv')
            if min(float(r['alpha']) for r in log)!=float(tests[1]['strength_min']):
                raise ValueError('Step lengths changed.')
            steps.extend(dict(case=name,tag='safe',seed=seed,**r) for r in log)

    names = ('lo','cylinder','ausgrid','london','pedestrian','solar','traffic','appliances',
             'etth1','ettm1','weather','camel','sdwpf')
    for name in names:
        folder = (src/('spaceM' if name in names[:2] else 'seriesM'))/name
        group = rows(folder/'scores.csv')
        paired(group,('base','step','relative'),['name','K','d','n','edges','secants','switches'])
        log = rows(folder/'guard.csv')
        if len(log)!=int(group[0]['K']):
            raise ValueError('Missing training stats for '+name)
        for r in log:
            if any(r[k] and float(r['next_'+k])>float(r[k]) for k in ('errors','bad','rms')):
                raise ValueError('Relative guard failed.')
            guards.append(dict(name=name,**r))
        transfer.extend({'group':'field',**r} for r in group)

    if list(map(len,(scores,probes,pairs,mesh,overlap,transfer)))!=[60,120,585,51,34,39]:
        raise ValueError('Incomplete transfer comparison.')
    for key,data in [('scores',scores),('tangent',probes),('charts',pairs),('strength',steps),
                     ('mesh',mesh),('overlap',overlap),('transfer',transfer),('guard',guards)]:
        table(dest/('step_'+key+'.csv'),data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    collect(p.parse_args().root,HERE/'results')
