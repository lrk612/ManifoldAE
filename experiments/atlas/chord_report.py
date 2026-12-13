"""Combine paired chart checks, projection statistics and two independent diagnostics."""
import argparse
from pathlib import Path

from report import HERE, rows, table


def variant(tag):
    key,i,*_ = tag.split('/')
    if key=='postH':
        return {'foot':'foot_20','midpoint':'midpoint_20','long':'foot_100'}.get(i,'post')
    return {'combinedG':'original','midpointH':'midpoint','footH':'foot'}[key]


def summary(folder,samples,identify=variant):
    pairs = rows(folder/'pairs.csv')
    for t in rows(folder/'tests.csv'):
        tag = t['tag']
        use = [r for r in pairs if (r['tag'],r['split'])==(tag,t['split'])]
        if len(use)!=int(t['K']):
            raise ValueError('Expected one measurement per expert.')
        row = dict(name=t['name'],K=t['K'],seed=folder.name[1:] if folder.name.startswith('s') else 1,
                   variant=identify(tag),tag=tag,split=t['split'])
        for k in ('n','accepted','no_expert','owner_bad','actual_bad','actual_max','switches',
                  'both','gap_max','side_max','transition_max','transition_c1_p95',
                  'transition_c1_max','cycle_jac_p95','soft','hard'):
            row[k] = t[k]
        for k in ('soft_w1','hard_w1'):
            row[k] = samples[tag][k]
        for part in ('train','test','cross'):
            for stat in ('pairs','bad','flat'):
                k = part+'_'+stat
                row[k] = sum(int(r[k]) for r in use)
            row[part+'_rho'] = max(float(r[part+'_rho'] or 0) for r in use)
            if part!='cross':
                row[part+'_errors'] = sum(int(r[part+'_errors']) for r in use)
        yield row


def collect(root,output):
    def read(pattern):
        return [r for f in sorted(root.glob(pattern)) for r in rows(f)]
    scores = {r['tag']:r for r in read('auditH/*/samples.csv')+read('probeH/*/samples.csv')}
    data = [r for kind in ('auditH','probeH','burstsH')
            for f in sorted((root/kind).glob('*/tests.csv')) for r in summary(f.parent,scores)]
    profile = read('burstsH/*/profile.csv')
    for r in data:
        if r['split']=='bursts':
            p = [q for q in profile if q['tag']==r['tag']]
            assert sum(int(q['test_incidence']) for q in p)==2*r['test_bad']
            assert sum(int(q['cross_incidence']) for q in p)==r['cross_bad']
            assert sum(int(q['n']) for q in p)==int(r['n'])
    projection = []
    for path in sorted(root.glob('postH/*/projection.csv')):
        log, = rows(path)
        log.setdefault('limit','20')
        projection.append(dict(tag='postH/'+path.parent.name,**log))
    table(output/'chords.csv',data)
    table(output/'chord_projection.csv',projection)
    table(output/'burst_profile.csv',profile)
    table(output/'curve_bound.csv',read('curveH/*.csv'))
    table(output/'observed_mesh.csv',read('meshH/*.csv'))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    collect(p.parse_args().root,HERE/'results')
