"""Reassemble both independent families and validate shared controls and support."""
import argparse
from collections import defaultdict
from itertools import product
import math
from pathlib import Path

from handoff_report import CASES,CUTS,FRESH,KS,LATE,LORENZ,account,check_frames
from report import HERE,rows,table
from segment_report import indexed,read,require,same


BEFORE = ('wide','residual','guarded','strong','strongwide')
AFTER = ('scalar','linear','angle','refresh')
WIDTH = ('constant','returnonly','adaptive','expand')
FAMILIES = {'GE':BEFORE,'GF':AFTER,'GH':WIDTH}


def prior(c,kind):
    return [r for r in rows(HERE/'results'/f'handoff_{kind}.csv') if r['case']==c]


def fit(root,c,group,modes,add):
    old = [r for r in prior(c,'planes') if r['tag']=='center']
    labels = [r['chart'] for r in old]
    width = CASES[c]+len(labels)
    name = 'width' if group=='GH' else 'training'
    log = indexed(read(root,group+'A',c,name),('tag',),product(modes))
    for (tag,),r in log.items():
        require(0<int(r['active'])<=int(r['K'])==width and int(r['changed_parent'])==0,
                'Unexpected winner or expert count.')
        if group=='GH':
            same(log['constant',],r,('upper','lower','exits_before','protected'))
            require(0<=int(r['violations'])<=int(r['protected'])<=int(r['lower']) and
                    0<=int(r['exits_after'])<=int(r['upper']),'Incorrect training width stats.')
        add(name,r)
    if group=='GE':
        planes = indexed(read(root,'GEA',c,'planes'),('tag','chart'),product(modes,labels))
        for (tag,k),r in planes.items():
            ref = next(v for v in old if v['chart']==k)
            same(ref,r,('frames','edges','n'))
            if tag=='wide':
                same(ref,r,('separated','quantile'))
            require(0<float(r['factor'])<=1 and 0<=int(r['retained'])<=int(r['n']),
                    'Invalid width.')
            if tag in ('guarded','strongwide'):
                sibling = 'residual' if tag=='guarded' else 'strong'
                same(planes[sibling,k],r,('q95','eligible','multiplier','quantile','drift_rms','separated'))
            add('planes',r)
    elif group=='GF':
        grid = [(t,k,str(j)) for t in modes for k in labels for j in range(1,5 if t=='refresh' else 2)]
        learn = indexed(read(root,'GFA',c,'learn'),('tag','chart','iteration'),grid)
        for (tag,k,j),r in learn.items():
            require(0<=int(r['eligible'])<=int(r['n']) and 0<float(r['scalar'])<=1.000001
                    and float(r['factor'])>0,'Invalid gate regression.')
            if j=='1':
                same(learn['linear',k,j],r,('n','eligible','before','scalar_risk','linear_risk'))
            add('learn',r)
    return width


def replay(records,splits,tags,metrics,hits,add):
    data = {(r['split'],r['tag'],r['test']):r for r in records}
    expect = set(product(splits,tags,('start','fit','floor')))
    require(len(data)==len(records) and expect<=set(data)<=expect|set(product(splits,tags,['matched'])),
            'Unexpected matched grid.')
    for (s,t,test),r in data.items():
        ref = metrics[s,t+'_fit']
        h = hits[s,t+'_fit','0.0']
        original = data[s,t,'fit']
        same(r,original,('n','internal','budget'))
        require(int(r['n'])==2*int(ref['valid']) and int(r['internal'])==2*int(ref['internal'])
                and r['budget']==hits[s,'center_fit','0.0']['copies'],'Incorrect switch or copy cap.')
        total = sum(int(r[k]) for k in ('inaccurate','parent_exit','child_exit'))
        require(0<=int(r['internal_failed'])<=int(r['failed'])==total<=int(r['n'])
                and int(r['after'])<=int(r['copies'])<=2*int(r['after']),'Bad failure partition.')
        if test in ('start','fit'):
            same(h,r,('after','copies'))
        if test=='fit':
            same(r,ref,('failed','internal_failed','inaccurate'))
        if test=='floor':
            require(r['after']==h['before'] and r['child_exit']=='0','Incorrect parent-only limit.')
        if test=='matched':
            require(0<float(r['factor']) and int(r['copies'])<=int(r['budget']),'Infeasible cap.')
        if test!='start':
            same(r,original,('inaccurate','parent_exit'))
            sign = float(r['factor'])-1.
            require(sign*(int(r['failed'])-int(original['failed']))>=0 and
                    sign*(int(r['copies'])-int(original['copies']))<=0,'Non-monotone response.')
        add('matched',r,('split','tag','test'))


def evaluate(root,c,group,modes,width,add):
    refs = {(r['split'],r['tag']):r for r in prior(c,'readout')}
    counts = {(r['split'],r['tag'],r['cutoff']):r for r in prior(c,'roots')}
    gates = ('base','center',*modes)
    tags = ('base',*[t+'_fit' for t in gates])
    for i,suffix in enumerate('GHIJ'):
        if i and c=='ks':
            continue
        splits = KS if c=='ks' else (LORENZ,FRESH,LATE[:2],LATE[2:])[i]
        def block(name,keys,grid):
            return indexed(read(root,group+suffix,c,name),keys,grid)
        a = block('readout',('split','tag'),product(splits,tags))
        h = block('roots',('split','tag','cutoff'),
                  product(splits,[t+e for t in gates for e in ('','_fit')],CUTS))
        f = block('fragments',('split','tag','degree'),product(splits,gates,('8','24')))
        g = block('graph',('split','tag','degree','role'),
                  product(splits,gates,('8','24'),('owner','support')))
        for (s,t),r in a.items():
            mode = t.split('_')[0]
            check_frames(r,a[s,'base'],r,CASES[c] if mode=='base' else width)
            if (s,t) in refs:
                same(r,refs[s,t],r.keys())
            require(all(r[k]=='0' for k in ('moved','parent_lost','parent_gained')),
                    'Original chart domain or owner changed.')
            if mode in ('wide','scalar',*WIDTH):
                same(r,a[s,'center_fit'],('valid','internal','switches'))
            if mode in ('scalar',*WIDTH):
                same(r,a[s,'center_fit'],('hard','bad_top','gap_p95','gap_max',
                                          'velocity_p95','velocity_max','inaccurate'))
            add('readout',r,('split','tag'))
        for (s,t,cut),r in h.items():
            account(r,h[s,'base',cut],h[s,t.split('_')[0],cut])
            if (s,t,cut) in counts:
                same(r,counts[s,t,cut],r.keys())
            require(r['gained']=='0','Activated a new parent collision.')
            add('roots',r,('split','tag','cutoff'))
        for (s,t,d),r in f.items():
            same(r,g[s,t,d,'support'],('K','active','points','pieces','outside'))
            same(f[s,'base',d],r,('parent_pieces',))
            require(int(r['parent_pieces'])<=int(r['inherited'])<=int(r['pieces']) and
                    int(r['extra'])==int(r['pieces'])-int(r['inherited']) and
                    0<=int(r['detached'])<=int(r['outside']) and r['points']==a[s,t+'_fit']['support'],
                    'Incorrect support fragmentation.')
            add('fragments',r,('split','tag','degree'))
        replay(read(root,group+suffix,c,'matched'),splits,gates[1:],a,h,add)


def generation(root,c,group,modes,width,add):
    center = {r['seed']:r for r in prior(c,'samples') if r['tag']=='center_fit'}
    for i,suffix in enumerate('CDEF'):
        seeds = (str(9501+i),str(9601+i))
        data = indexed(read(root,group+suffix,c,'samples'),('seed','tag'),
                       product(seeds,[t+'_fit' for t in modes]))
        for (seed,tag),r in data.items():
            require(int(r['K'])==width and r['name']==('ks' if c=='ks' else 'lorenz') and
                    all(float(r[f])>=0 for f in ('soft_w1','hard_w1')),'Invalid samples.')
            if group=='GH':
                same(center[seed],r,('hard_w1',))
            add('samples',r)
    if group=='GE':
        for r in prior(c,'samples'):
            if r['tag'] in ('base_fit','center_fit'):
                add('samples',r)


def collect(root,dest):
    tables = defaultdict(list)
    for c in CASES:
        seen = {}
        def add(key,r,axes=()):
            for f,v in r.items():
                if f not in ('case','name','split','tag','test') and v!='':
                    require(math.isfinite(float(v)),f'Nonfinite {key} {f}.')
            ix = key,tuple(r[f] for f in axes)
            if axes and ix in seen:
                same(seen[ix],r,r.keys())
                return
            seen[ix] = r
            tables[key].append(dict(r,case=c))
        for group,modes in FAMILIES.items():
            width = fit(root,c,group,modes,add)
            evaluate(root,c,group,modes,width,add)
            generation(root,c,group,modes,width,add)
    dest.mkdir(exist_ok=True,parents=True)
    for key,data in tables.items():
        table(dest/f'drift_{key}.csv',data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
