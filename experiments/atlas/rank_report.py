"""Validate paired designs and publish the geometry and intervention tables."""
import argparse
import math
from collections import defaultdict
from pathlib import Path

from corridor_report import CASES,check_counts,check_eval
from report import HERE,NAMES,rows,table
from segment_report import KS,LORENZ,FRESH,indexed,read,require,same


LATE = ('20271201','20271208','20271215','20271222')
MODES = ('start','receiver','high','random','low')
ARMS = MODES[2:]
SWAPS = MODES+('gate','experts','temperature')


def geometry(data,extra):
    grid = [(k,g,t) for k in ('16','64') for g in ('all','matched','stable')
            for t in ('case','control') if g!='all' or t=='case']
    ref = indexed(data,('k','group','side'),grid)
    for r in data:
        same(r,extra,('starts','confirmed'))
        n = int(r['n'])
        require(0<=n<=2*int(r['confirmed']),'Invalid root sample size.')
        if not n:
            continue
        require(-1.e-7<=float(r['extra'])<=1.0000001 and
                0<=float(r['tail'])<=float(r['actual'])+1.e-7,'Invalid residual.')
        require(0<=int(r['jointly'])<=min(int(r['near_full']),int(r['flat'])) and
                max(int(r[t]) for t in ('larger','near_full','flat'))<=n,'Invalid paired counts.')
    for k in ('16','64'):
        total,match,stable = [int(ref[k,g,'case']['n']) for g in ('all','matched','stable')]
        require(total==2*int(extra['confirmed']) and 0<=stable<=match<=total,'Invalid subset.')
        for g in ('matched','stable'):
            a = ref[k,g,'case']
            same(a,ref[k,g,'control'],('n','larger'))
            same(a,ref['16',g,'case'],('n',))


def transfers(root,case,append):
    for job,key in [('SF','bank'),('SG','choices')]:
        data = read(root,job,case,key)
        index = indexed(data,('arm',),[(a,) for a in ARMS])
        for r in data:
            same(r,index['high',],('n','total'))
            n = int(r['n'])
            require(0<n<=int(r['total']) and 0<=int(r['ready'])<=n,'Invalid quota.')
            if job=='SG':
                require(0<=int(r['above'])<=min(n,int(r['conflict'])),'Invalid high count.')
                if r['arm']=='high':
                    require(n==int(r['above'])==int(r['common']),'Invalid high arm.')
                if r['arm']=='low':
                    require(int(r['common'])==0,'High and low arms intersect.')
            append('bank',case,dict(stage=key,**r))
    grid = [(m,a) for m in MODES for a in ARMS]
    assign = indexed(read(root,'SI',case,'assign'),('tag','subset'),grid)
    margin = indexed(read(root,'SQ',case,'margin'),('tag','subset'),grid)
    for m,a in grid:
        u,v = assign[m,a],margin[m,a]
        same(u,index[a,],('n',))
        same(u,v,('n','clear'))
        n,ready,exited,target,clear,accepted = [int(u[k]) for k in
              ('n','ready','exited','target','clear','accepted')]
        require(0<=accepted<=min(clear,ready) and max(ready,exited,target)<=n and
                clear<=min(exited,target),'Invalid assignment counts.')
        require(clear<=int(v['bias'])<=int(v['contrast'])<=int(v['correct'])<=n and
                clear<=int(v['ceiling'])<=n,'Invalid routing bound.')
        same(margin['start',a],v,('affected','ceiling'))
        if m=='receiver':
            same(margin['start',a],v,[k for k in v if k!='tag'])
        append('transfer',case,{**u,**v})


def collect(root,dest):
    result = defaultdict(list)
    def append(key,case,r):
        for field,v in r.items():
            if field not in ('tag','stage','arm','subset','name','group','side','split') and v!='':
                require(math.isfinite(float(v)),f'Nonfinite {key} {field}.')
        result[key].append(dict(case=case,**r))

    def reference(key,fields):
        return {tuple(r[col] for col in fields):r for r in
                rows(HERE/'results'/f'separator_{key}.csv') if r['tag']=='grow_wide'}
    prior = reference('held',('case','split'))
    continuous = reference('fixed',('case','split'))
    generation = reference('samples',('case','seed'))
    surfaces = read(root,'SD','ks','surface')
    indexed(surfaces,('name','scale','k'),[(name,s,k) for name in NAMES
            for s in ('0.04','0.12') for k in ('0','16','64')])
    for r in surfaces:
        require(int(r['d'])==(1 if r['name']=='circle' else 2) and int(r['n'])==1024 and
                -1.e-7<=float(r['extra'])<=float(r['extra90'])<=1.0000001,'Invalid reference.')
        append('surface',r['name'],r)

    for case,K in CASES.items():
        transfers(root,case,append)
        for seed in range(9501,9505):
            data = read(root,'SM' if seed<9503 else 'SO',case,str(seed))
            idx = indexed(data,('tag','seed'),[(m,str(seed)) for m in MODES])
            same(idx['start',str(seed)],generation[case,str(seed)],('soft_w1','hard_w1'))
            for r in data:
                require(int(r['K'])==K and r['name']==('ks' if case=='ks' else 'lorenz')
                        and min(float(r[k]) for k in ('hard_w1','soft_w1'))>=0.,'Invalid sample.')
                append('samples',case,r)
        sets = [KS] if case=='ks' else [LORENZ,FRESH,LATE[:2],LATE[2:]]
        for splits,j,e,t in zip(sets,('SA','SB','SC','SE'),('SK','SJ','SL','SN'),('SU','SW','SY','SZ')):
            data = read(root,j,case,'rank')
            require(set(r['split'] for r in data)==set(splits)-{'standard'},'Unpaired geometry.')
            swapped = read(root,t,case,'swap')
            z = indexed(swapped,('tag','split'),[(m,s) for s in splits for m in SWAPS])
            for split in splits:
                key = (case,split)
                if split!='standard':
                    ref = (continuous[key] if case!='ks' else
                           dict(starts=prior[key]['active'],confirmed=prior[key]['active']))
                    items = [r for r in data if r['split']==split]
                    geometry(items,ref)
                    for r in items:
                        append('geometry',case,r)
                data_e = read(root,e,case,split)
                u = indexed(data_e,('tag','split'),[(m,split) for m in MODES])
                start = u['start',split]
                if key in prior:
                    same(start,prior[key],[k for k in start if k!='tag'])
                if case!='ks':
                    same(start,continuous[key],('valid','failed','soft','hard','bad_top','overlap'))
                    same(dict(starts=start['active'],confirmed=z['start',split]['continuous']),
                         continuous[key],('starts','confirmed'))
                for r in data_e:
                    check_counts(r,K)
                    check_eval(r,K)
                    same(r,z[r['tag'],split],list(r))
                    append('held',case,r)
                for tag in SWAPS:
                    r = z[tag,split]
                    check_counts(r,K)
                    check_eval(r,K)
                    if case!='ks':
                        require(0<=int(r['flow_top'])<=int(r['continuous'])<=int(r['active']),
                                'Invalid flow roots.')
                    if tag in ('receiver','experts'):
                        same(r,start,('changes','shared','valid','overlap','median'))
                        if float(r['deviation'])==0:
                            same(r,z['receiver',split],[k for k in r if k!='tag'])
                    if tag=='gate':
                        same(r,u['high',split],('changes','shared','valid','overlap','median'))
                    if tag=='temperature':
                        same(r,start,('changes','valid','hard','bad_top'))
                        if case!='ks':
                            same(r,z['start',split],('flow_top',))
                        same(r,z['high',split],('train_extra',))
                    append('swap',case,r)
    dest.mkdir(parents=True,exist_ok=True)
    for k,records in result.items():
        table(dest/f'rank_{k}.csv',records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
