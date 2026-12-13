"""Check paired coordinate masks, support sizes and the ordered-length certificate."""
import argparse
import math
from pathlib import Path

from readout_report import aggregate
from report import HERE,NAMES,rows,table
from step_report import paired


TAGS = ('base','full','normal','bounded','smooth')
FIELDS = ('base','full','normal','smooth')


def unique(source,tags):
    if len(source)!=len(tags) or set(tags)!={r['tag'] for r in source}:
        raise ValueError(f'Expected one record per method {tags}.')
    return {r['tag']:r for r in source}


def match(a,b,columns,tol=1.e-6):
    for k in columns:
        if a[k]!=b[k] and not math.isclose(float(a[k]),float(b[k]),rel_tol=tol,abs_tol=tol):
            raise ValueError(f'Mismatched {k} across paired jobs.')


def fits(data,root,alt,case,seed,filename,field=False):
    for folder,tags in [(root,('full','normal')),(alt,('full' if field else 'bounded','smooth'))]:
        direction = tags[1]=='normal'
        group = unique(rows(folder/(filename if direction or not field else 'slope.csv')),tags)
        if direction:
            first = group['full']
            match(first,group['normal'],('normal_energy','coefficients'))
        for tag,r in group.items():
            match(first,r,('sites','centers','ridge'))
            if int(r.get('remaining',0)) or int(r['centers'])!=384:
                raise ValueError('Incomplete training projection or design.')
            data.append(dict(case=case,seed=seed,fit='direction' if direction else 'slope',**r))


def dynamic(src,logs):
    scores,probes,charts = [],[],[]
    for case in ('ks','ks_d','l8','l23'):
        a,b = src/'liftN'/case,src/'slopeN'/case
        fits(logs,a,b,case,1,'strength.csv')
        branches = {}
        for root,tags in [(a,TAGS[:3]),(b,('base','bounded','smooth'))]:
            tests = rows(root/'tests.csv')
            details = rows(root/'pairs.csv')
            tangents = rows(root/'tangent.csv')
            w1 = unique(rows(root/'samples.csv'),tags)
            K = int(tests[0]['K'])
            if len(tests)!=9 or len(tangents)!=18 or len(details)!=9*K:
                raise ValueError('Incomplete run in '+str(root))
            splits = ('standard','bursts','val_bursts') if case.startswith('ks') else ('20261220','20261224','20261225')
            for split in splits:
                batch = [r for r in tests if r['split']==split]
                paired(batch,tags,['K','n','edges','fixed','switches','retained'])
                for basis in ('trajectory','pca32'):
                    block = [r for r in tangents if r['split']==split and r['basis']==basis]
                    paired(block,tags,['n','directions','overlap','sites','near_zero','sigma_min','sigma_max'])
                    probes.extend(dict(case=case,**r) for r in block if root==a or r['tag']!='base')
                for r in batch:
                    tag = r['tag']
                    if r['fixed']!=r['retained'] or int(r['added']) or int(r['fail'])!=int(r['switches'])-int(r['both']):
                        raise ValueError('Inconsistent switches.')
                    records = [s for s in details if s['split']==split and s['tag']==tag]
                    if sorted(int(s['expert']) for s in records)!=list(range(K)):
                        raise ValueError('Incomplete expert check.')
                    keys = ['owned','train_support','test_support']
                    keys += [u+'_'+v for u in ('train','test','cross') for v in ('pairs','flat','min_slope')]
                    for s in records:
                        index = split,s['expert']
                        match(branches.setdefault(index,s),s,keys)
                    row = dict(case=case,**r,**aggregate(records),
                               **{k:w1[tag][k] for k in ('hard_w1','soft_w1')})
                    if tag in ('base','bounded','smooth') and (row['train_bad'] or row['train_errors'] or int(r['accepted'])!=K):
                        raise ValueError('Training admission failed.')
                    ref = branches.setdefault(split,row)
                    match(ref,row,('n','fixed','switches'))
                    if root==b and tag=='base':
                        match(ref,row,('test_bad','cross_bad','hard','soft','fail','hard_w1','soft_w1'))
                        continue
                    scores.append(row)
                    charts.extend(dict(case=case,**s) for s in records)
    return scores,probes,charts


def analytic(src,logs):
    mesh,overlap = [],[]
    for seed in (1,4,5,6,7):
        for name in NAMES if seed<6 else ('klein',):
            a,b = [src/key/str(seed)/name for key in ('meshN','smeshN')]
            fits(logs,a,b,name,seed,'strength.csv')
            for root,tags in [(a,TAGS[:3]),(b,('base','bounded','smooth'))]:
                group = unique(rows(root/'mesh.csv'),tags)
                tests = unique(rows(root/'overlap.csv'),tags)
                if root==a:
                    ref,old = group['base'],tests['base']
                else:
                    match(ref,group['base'],('hard','soft','gap_max','hard_w1','soft_w1'))
                    match(old,tests['base'],('max_secant','outside'))
                for tag in tags:
                    if root==b and tag=='base':
                        continue
                    mesh.append(dict(seed=seed,**group[tag]))
                    overlap.append(tests[tag])
            paired(mesh[-5:],TAGS,['K','edges','n','sites','directions','overlap_sites','A','U','sigma_min','sigma_max'])
            paired(overlap[-5:],TAGS,['triple_groups','triple_points','ordered_pairs','ordered_triples'])
            for r in overlap[-5:]:
                if (int(r['ordered_triples'])==0)!=(not r['triple_c1_max'] and not r['cocycle_max']):
                    raise ValueError('Missing triple results.')
    return mesh,overlap


def spatial(src,logs):
    records,orders,gaps = [],[],[]
    for name in ('lo','cylinder'):
        a = src/'fieldPairN'/name
        fits(logs,a,a,name,1,'fit.csv',True)
        raw = unique(rows(a/'scores.csv'),FIELDS)
        paired(list(raw.values()),FIELDS,['name','K','d','n','edges','secants','switches'])
        records.extend(raw.values())
        data = rows(src/'fieldPairN'/(name+'.csv'))
        if len(data)!=12:
            raise ValueError('Missing length estimates.')
        for split in ('train','test','union'):
            batch = [r for r in data if r['split']==split]
            paired(batch,FIELDS,['n','ties','observed','epsilon','stride','sub_length','cost','required',
                                 'threshold','unweighted','greedy','changed','required64','ties64'])
            for r in batch:
                L,c,err = (float(r[k]) for k in ('sub_length','cost','hard'))
                if float(r['epsilon'])!=.05 or float(r['required'])<float(r['unweighted']):
                    raise ValueError('Changed target or weaker certificate.')
                if abs(max(0.,L-.05*c)-float(r['required']))>1.e-8 or float(r['decoded'])+1.e-7<L-err*c:
                    raise ArithmeticError('Invalid length estimate.')
                if split=='test' and abs(err-float(raw[r['tag']]['owner_rms']))>1.e-6:
                    raise ValueError('Use all test frames for length diagnostics.')
            orders.extend(batch)
        joint = next(r for r in data if r['tag']=='base' and r['split']=='union')
        adjacent = rows(src/'fieldPairN'/(name+'_gaps.csv'))
        if sum(int(r['n']) for r in adjacent)!=int(joint['n'])-2:
            raise ValueError('Missing neighboring pairs.')
        for key in ('observed','decoded'):
            if abs(sum(float(r[key]) for r in adjacent)-float(joint[key]))>1.e-8:
                raise ValueError('Pair lengths differ from the union experiment.')
        gaps.extend(adjacent)
    return records,orders,gaps


def collect(src,dest):
    logs = []
    scores,probes,charts = dynamic(src,logs)
    mesh,overlap = analytic(src,logs)
    fields,length,gaps = spatial(src,logs)
    datasets = dict(scores=scores,tangent=probes,charts=charts,mesh=mesh,overlap=overlap,
                    field=fields,length=length,fit=logs)
    if [len(group) for group in datasets.values()]!=[60,120,585,85,85,8,24,92]:
        raise ValueError('Missing paired results.')
    datasets['gaps'] = gaps
    for name,data in datasets.items():
        table(dest/('lift_'+name+'.csv'),data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    collect(p.parse_args().root,HERE/'results')
