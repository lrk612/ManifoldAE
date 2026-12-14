"""Audit the noise grid, paired samplers and fixed-coordinate decoder ablations."""
import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from corridor_report import CASES,check_eval
from ramp_fit import alternatives
from ramp_joint import paths
from ramp_path import solve
from ramp_safe import MODES,BAND
from report import HERE,NAMES,rows,table
from segment_report import KS,indexed,read,require,same


SEEDS = ('9501','9502','9503','9504','9601','9602','9603','9604')
ARMS = (*MODES,'tie','band')


def unpack(raw):
    n = len(raw)//25
    keys = [(str(k),str(g),str(d)) for k in range(n) for g in range(5) for d in range(5)]
    index = indexed(raw,('step','gate','inverse'),keys)
    times = [float(index[str(k),'0','0']['t']) for k in range(n)]
    require(n>=5 and np.allclose(times,np.linspace(.01,.99,100)[-n:]),'Unexpected Euler grid.')
    require(all(float(index[k,g,d]['t'])==times[int(k)] for k,g,d in keys),'Time mismatch.')
    vals = np.array([[float(index[key][s]) for s in ('fit','soft','probe','probe_soft')]
                     for key in keys]).reshape(n,5,5,4)
    require(np.isfinite(vals).all() and (vals>=0).all() and
            (vals[...,1::2]<=vals[...,0::2]+1.e-5).all(),'Invalid risks.')
    return times,vals


def audit(path,actual):
    require([(str(i),str(j),str(k)) for i,(j,k) in enumerate(path)]==
            [(r['step'],r['gate'],r['inverse']) for r in actual],'Different calibration path.')


def risk_table(root,c,append):
    times,cost = unpack(read(root,'UA',c,'risk'))
    p = solve(cost[...,0])
    plan = read(root,'UA',c,'plan')
    audit(p,plan)
    require(times==[float(r['t']) for r in plan],'Unexpected plan times.')
    warps = paths(cost[...,:2])
    for job in ('UF','UG'):
        actual = read(root,job,c,'paths')
        require(len(actual)==2*len(times),'Incorrect number of coefficients.')
        for k,v in warps.items():
            audit(v,[r for r in actual if r['tag']==k])
    modes = [alternatives(p,4),warps]
    for mix,jobs in zip(modes,[('UB','UC','UD','UE'),('UF','UG')]):
        for job in jobs:
            check = read(root,job,c,'check')
            index = indexed(check,('gate','inverse'),[(str(i),str(j))
                            for i,j in np.vstack(list(mix.values()))])
            require(max(float(r['error']) for r in index.values())<1.e-5,'Incorrect Soft path.')
        for k,v in mix.items():
            for step,(i,j) in enumerate(v):
                a,b,u,w = cost[step,i,j]
                append('path',c,dict(tag=k,step=step,t=times[step],gate=i/4,inverse=j/4,
                                     fit=a,soft=b,probe=u,probe_soft=w))
    return dict(**modes[0],**modes[1])


def generation(root,c,modes,append):
    before = {(r['seed'],r['tag']):r for r in rows(HERE/'results/pact_samples.csv') if r['case']==c}
    truth = {'start':'start','gate':'unordered','full':'unordered_repair'}
    complete = []
    for job in ('UB','UC','UD','UE','UF','UG'):
        vals = read(root,job,c,'samples')
        require(all(int(v['K'])==CASES[c] and v['name']==('ks' if c=='ks' else 'lorenz')
                    and min(float(v[k]) for k in ('soft_w1','hard_w1'))>0 for v in vals),
                'Incorrect sampling setup.')
        complete.extend(vals)
    index = indexed(complete,('seed','tag'),[(s,k) for s in SEEDS for k in modes])
    for seed in SEEDS:
        for k in modes:
            r = index[seed,k]
            if seed in SEEDS[:4] and k in truth:
                same(r,before[seed,truth[k]],('soft_w1','hard_w1'))
            append('samples',c,r)


def combined(root,c,append,band=False):
    prefix = 'V' if band else 'U'
    tags = ('band','band_path') if band else ('both','protected')
    times,cost = unpack(read(root,prefix+'K',c,'risk'))
    _,old = unpack(read(root,'UA',c,'risk'))
    require(np.allclose(cost[:,:,0],old[:,:,0],rtol=1.e-6,atol=1.e-8),
            'Training noise or baseline changed.')
    route = paths(cost[...,:2])['worst']
    require((route[-1]==4).all(),'Missing endpoint.')
    complete = []
    for job in [prefix+k for k in 'LMNO']:
        audit(route,read(root,job,c,'path'))
        check = indexed(read(root,job,c,'check'),('gate','inverse'),[(str(i),str(j)) for i,j in route])
        require(max(float(r['error']) for r in check.values())<1.e-5,'Soft mixture mismatch.')
        complete.extend(read(root,job,c,'samples'))
    index = indexed(complete,('seed','tag'),[(s,k) for s in SEEDS for k in tags])
    for k,path in zip(tags,(np.full_like(route,4),route)):
        for step,(i,j) in enumerate(path):
            a,b,u,w = cost[step,i,j]
            append('path',c,dict(tag=k,step=step,t=times[step],gate=i/4,inverse=j/4,
                                 fit=a,soft=b,probe=u,probe_soft=w))
        for seed in SEEDS:
            r = index[seed,k]
            require(int(r['K'])==CASES[c] and r['name']==('ks' if c=='ks' else 'lorenz')
                    and min(float(r[w]) for w in ('soft_w1','hard_w1'))>0,'Invalid samples.')
            append('samples',c,r)


def geometry(root,c,append):
    old = {r['split']:r for r in rows(HERE/'results/pact_readout.csv')
           if r['case']==c and r['tag']=='unordered_repair'}
    ties, = read(root,'UI',c,'ties')
    actual, = [r for r in rows(HERE/'results/pact_ties.csv') if r['case']==c and r['tag']=='unordered']
    same(ties,actual,ties.keys())
    raw = []
    for job in (('UJ',) if c=='ks' else ('UJ','UQ','UR','US')):
        raw.extend(read(root,job,c,'readout'))
    grid = indexed(raw,('split','tag'),[(s,m) for s in old for m in MODES])
    same(read(root,'VA',c,'ties')[0],ties,ties.keys())
    other = []
    for job in (('VJ',) if c=='ks' else ('VJ','VQ','VR','VS')):
        other.extend(read(root,job,c,'readout'))
    more = indexed(other,('split','tag'),[(s,m) for s in old for m in BAND])
    require(len(old)==(len(KS) if c=='ks' else 8),'Incomplete reference.')
    for split,prev in old.items():
        control = grid[split,'repair']
        same(control,prev,('soft','hard','failed','uncovered','outside','secants','valid'))
        same(control,more[split,'repair'],('roundtrip_p95','soft','uncovered','failed','grid_outside'))
        for m in ARMS:
            r = (grid if m in MODES else more)[split,m]
            check_eval(r,CASES[c])
            same(r,control,('n','K','d','switches','valid','support','ordered_pairs','ordered_triples'))
            require(int(r['member_raw_lost'])==int(r['member_raw_gained'])==0 and
                    int(r['uncovered'])==int(control['uncovered'])+int(r['member_lost_frames'])
                    -int(r['member_gained_frames']),'Changed support or counts.')
            require(0<=int(r['grid_outside'])<=int(r['ordered_pairs']),'Bad transition count.')
            append('readout',c,dict(roots=prev['roots'],**r))


def surfaces(root,append):
    prev = {(r['name'],r['seed'],r['tag']):r for r in rows(HERE/'results/pact_surface.csv')}
    for name in NAMES:
        for seed in ('1','4','5'):
            f = root/'studyUY'/seed/name
            data = indexed(rows(f/'metrics.csv'),('tag',),[(m,) for m in ('start',*MODES)])
            fit = indexed(rows(f/'strength.csv'),('tag',),[(m,) for m in MODES])
            b = root/'studyVY'/seed/name
            more = indexed(rows(b/'metrics.csv'),('tag',),[(m,) for m in ('start',*BAND)])
            extra = indexed(rows(b/'strength.csv'),('tag',),[(m,) for m in BAND])
            for tag in ('start','repair'):
                same(data[tag,],more[tag,],('roundtrip_p95','soft','outside','tangent_rms'))
            for m in ('start',*ARMS):
                r = (data if m in ('start',*MODES) else more)[m,]
                ref = prev[name,seed,'repair']
                same(r,ref,('name','seed','K','d','support','overlap','test_pairs','ordered_pairs',
                            'ordered_triples','sigma_min','sigma_max'))
                if m in ('start','repair'):
                    same(r,prev[name,seed,m],('soft','hard','tangent_rms','outside','roundtrip_p95'))
                if m!='start':
                    same((fit if m in MODES else extra)[m,],dict(valid=ref['ties'],edges=ref['edges']),
                         ('valid','edges'))
                require(int(r['n'])==4096 and int(r['support'])==int(r['sites'])
                        and 0<=int(r['outside'])<=int(r['ordered_pairs'])
                        and max(float(r[k]) for k in ('soft_check','noisy_check'))<1.e-5
                        and float(r['jvp_check'])<1.e-8,'Unmatched surface.')
                append('surface',name,r)


def collect(root,dest):
    out = defaultdict(list)
    def append(key,c,row):
        for k,v in row.items():
            if k not in ('split','tag','name') and v!='':
                require(math.isfinite(float(v)),f'Nonfinite {key} {k}.')
        out[key].append(dict(case=c,**row))
    for c in CASES:
        modes = risk_table(root,c,append)
        generation(root,c,modes,append)
        combined(root,c,append)
        combined(root,c,append,band=True)
        geometry(root,c,append)
    surfaces(root,append)
    dest.mkdir(exist_ok=True,parents=True)
    for k,data in out.items():
        table(dest/f'ramp_{k}.csv',data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
