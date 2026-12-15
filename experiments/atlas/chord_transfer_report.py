"""Collect the fixed-position, held-out and independent-projection comparisons."""
import argparse
from collections import defaultdict
from pathlib import Path

from chord_controls import AIM,aim_controls,controls,readout
from join_report import HERE, PAIRS, SEEDS, check, close, exactly, shared, take
from report import table
from sector_report import subset

DATA = (1,452001,452002)
MODES = ('diffusion','clean')
FIXED = ('residual','double','local','plane')
ARMS = ('difference','continue','spatial',*FIXED)
GUARDS = ('difference','residual','plane','tail','guard')
KNOWN,TEST,FRESH = 451172,451174,451175
MARGIN = ('axis','quarter')
HOLDOUT = 451177


def training(src,out,ref,d,seed,mode):
    key = dict(data_seed=d,mode=mode,seed=seed)
    folder = src/'chordFit'/f'd{d}'/mode/f's{seed}'
    if d!=1:
        first, = take(folder/'base.csv',**key,name='lorenz',batch=256,steps=100000,
                      expert_steps=6000,fit_steps=3000)
        out['base'].append(first)
    else:
        stem = 'sector_clean_' if mode=='clean' else 'sector_'
        original = take(ref/(stem+'split_training.csv'))
        select = subset(take(ref/(stem+'selection.csv')),seed=seed,arm='residual')
        exactly(select,'expert',map(str,range(8)),key)
    arms = {}
    for arm in (*ARMS[1:],'tail','guard'):
        if d==1 and arm in ('continue','spatial','residual'):
            raw, = subset(original,seed=seed,arm=arm)
            row = dict(**raw,data_seed='1',mode=mode,conflicts=str(sum(int(r['conflicts']) for r in select)))
        else:
            row, = take(folder/(arm+'.csv'),**key,arm=arm,steps=3000,batch=128)
        check(int(row['k'])==8+int(row['splits']),key)
        arms[arm] = row
        out['training'].append(row)
    shared(list(arms.values()),('observations','conflicts','steps','batch'),key)
    shared([r for arm,r in arms.items() if arm!='continue'],('k','parameters','splits'),key)
    shared([arms[a] for a in (*FIXED,'tail','guard')],
           ('gate','candidates','graph','edges'),key)
    if d!=1:
        shared([first,arms['continue']],('gate','edges','observations'),key)
    return arms


def partitions(groups,r):
    key = r['arm']
    check(len(groups)==9,key)
    idx = {(g['group'],g['domain']):g for g in groups}
    names = ('all','parent','child')
    domains = ('all','inside','outside')
    check(set(idx)=={(n,d) for n in names for d in domains},key)
    all_edges = idx['all','all']
    shared([r,all_edges],('switches','fail','valid','tie_fail','across_bad'),key)
    if int(r['valid']):
        for k in ('velocity_gap_p95','velocity_gap_max','tie_side_p95','tie_side_max'):
            check(close(all_edges[k],r[k]),(key,k))
    for k in ('switches','fail','valid','tie_fail','across_bad','opposed','cancelled'):
        for n in names:
            check(int(idx[n,'all'][k])==sum(int(idx[n,d][k]) for d in domains[1:]),(key,n,k))
        for d in domains:
            check(int(idx['all',d][k])==sum(int(idx[n,d][k]) for n in names[1:]),(key,d,k))
    for n in ('parent','child'):
        for k in ('fail','switches'):
            check(idx[n,'all'][k]==r[n+'_'+k],key)
    return all_edges['switch_digest'],idx['parent','all']['switch_digest']


def audit(src,out,ref,d,seed,mode,batch,fits,study=''):
    label = dict(data_seed=str(d),mode=mode,test_seed=str(batch))
    margin = study=='margin_'
    tag = 'chordTail' if batch==FRESH else ('chordAudit' if d==1 else 'chordTransfer')
    arms = GUARDS if batch==FRESH else (('difference',*FIXED) if batch==KNOWN else ARMS)
    if margin:
        tag,arms = 'chordMarginAudit',('difference','residual',*MARGIN)
    if study=='aim_':
        tag,arms = 'chordAimAudit',('difference',*AIM)
    folder = src/tag/f'd{d}'/mode/f'test{batch}'
    data = {}
    for file in ('split','seams','charts'):
        rows = take(folder/f'lorenz_{seed}_{file}.csv',seed=seed)
        check({r['arm'] for r in rows}==set(arms),label)
        data[file] = rows
        out[study+file].extend(dict(**label,**r) for r in rows)
    scores = data['split']
    exactly(scores,'arm',arms,label)
    shared(scores,('tracks','frames','parent_switches','original','forced_original'),label)
    original, = subset(scores,arm='difference')
    signatures = {}
    for r in scores:
        arm = r['arm']
        charts = subset(data['charts'],arm=arm)
        count = int(r['k'])
        exactly(charts,'expert',map(str,range(count)),label)
        check(int(r['frames'])==20000 and int(r['frames'])==sum(int(c['owners']) for c in charts),label)
        check(int(r['points'])==sum(int(c['points']) for c in charts),label)
        check(count==(8 if arm=='difference' else int(fits[arm]['k'])),label)
        check(0<=int(r['double_ok'])<=int(r['overlap'])<=int(r['frames']),label)
        check(0<=int(r['forced_isolated'])<=int(r['forced_rescued'])<=int(r['forced_original']),label)
        check(float(r['parent_delta'])<=1.e-10,label)
        for prefix,field in (('top_','top'),('','hermite')):
            keep = int(r[prefix+'kept'])
            check(keep+int(r[prefix+'lost'])==int(original[field]),label)
            check(keep+int(r[prefix+'new'])==int(r[field]),label)
            check(0<=int(r[prefix+'recovered_over10'])<=int(r[prefix+'recovered'])
                  <=int(r[prefix+'lost']),label)
        signatures[arm] = partitions(subset(data['seams'],arm=arm),r)
        if batch==KNOWN and arm in ('difference','residual'):
            old, = subset(ref,seed=seed,arm=arm,mode=mode,test_seed=batch)
            check(all(old[k]==v for k,v in r.items()),label)
    check(len({v[1] for v in signatures.values()})==1,label)
    if margin:
        for arm in ('residual',*MARGIN):
            row, = subset(scores,arm=arm)
            if batch==TEST and arm=='residual':
                old, = subset(out['split'],**label,arm=arm,seed=seed)
                check(all(old[k]==v for k,v in row.items()),label)
            if arm in MARGIN and int(fits[arm]['added'])==0:
                old, = subset(scores,arm='residual')
                check(all(old[k]==v for k,v in row.items() if k!='arm'),label)
        return
    match = [r for r in scores if r['arm'] not in ('difference','spatial','continue')]
    check(len({signatures[r['arm']][0] for r in match})==1,label)
    shared(match,('switches','inside','valid','child_switches','overlap','points','active'),label)
    for expert in range(int(match[0]['k'])):
        shared([subset(data['charts'],arm=r['arm'],expert=expert)[0] for r in match],
               ('points','segments','pairs','parent','owners','components','largest'),label)


def consistency(out):
    for d in DATA[1:]:
        g = subset(out['base'],data_seed=d)
        shared(g,('projection','trajectories','observations','nn','ts'),d)
        for seed in SEEDS:
            pair = subset(g,seed=seed)
            exactly(pair,'mode',MODES,d)
            shared(pair,('initial','rng','steps','batch'),d)
    for k in ('observations','trajectories','projection'):
        check(len({r[k] for r in out['base']})==2,k)
    seen = set()
    for d in DATA:
        for test in ((KNOWN,TEST,FRESH) if d==1 else (TEST,FRESH)):
            tracks = {r['tracks'] for r in subset(out['split'],data_seed=d,test_seed=test)}
            check(len(tracks)==1 and not tracks&seen,(d,test))
            seen.update(tracks)

def generation(src,out,ref,d,seed,meta):
    batch = []
    for arm in ('difference',*FIXED,'tail','guard'):
        folder = 'chordExtra' if arm in ('tail','guard') else 'chordGenerate'
        data = take(src/folder/f'{d}_{seed}_{arm}_samples.csv',data_seed=d,arm=arm,seed=seed,
                    name='lorenz',n=5000,steps=100,recalibrated=1)
        check(len(data)==len(PAIRS) and {(r['draw'],r['mode']) for r in data}==PAIRS,arm)
        for r in data:
            readout(r,arm)
            check(float(r['w1'])>=0,r)
            baseline, = subset(ref[0],name='lorenz',seed=seed,arm='difference',draw=r['draw'],
                               mode=r['mode'],recalibrated=1)
            shared([r,baseline],('initial','steps','n'),arm)
            if d==1 and arm in ('difference','residual'):
                if arm=='residual':
                    baseline, = subset(ref[1],seed=seed,arm=arm,draw=r['draw'],
                                       mode=r['mode'],recalibrated=1)
                shared([r,baseline],('switch','parameters'),arm)
                check(close(r['w1'],baseline['w1']),arm)
        batch.extend(data)
    shared(batch,('switch',),(seed,d))
    shared([r for r in batch if r['arm']!='difference'],('parameters',),d)
    front = subset(batch,arm='difference')[0]
    for r in batch:
        if r['arm']!='difference':
            check(int(r['parameters'])-int(front['parameters'])==
                  int(meta[r['arm']]['parameters'])-int(meta['continue']['parameters']),r)
    out['samples'].extend(batch)


def v7(src,out,d):
    records = take(src/'chordVSeven'/f'd{d}'/'v7.csv',data_seed=d,seed=1,arm='v7',
                   test_seed=TEST,n=5000,steps=100)
    check(len(records)==len(PAIRS) and {(r['draw'],r['mode']) for r in records}==PAIRS,d)
    shared(records+subset(out['split'],data_seed=d,test_seed=TEST),('tracks',),d)
    shared(records+subset(out['training'],data_seed=d),('observations',),d)
    for r in records:
        readout(r,d)
        group = subset(out['samples'],data_seed=d,mode=r['mode'],draw=r['draw'])
        shared(group+[r],('initial','steps','n'),d)
        check(float(r['w1'])>=0 and float(r['nrmse'])>=0,r)
    out['v7'].extend(records)


def noise(src,out,d,seed,mode):
    key = dict(data_seed=d,seed=seed,mode=mode,test_seed=TEST)
    data = take(src/'chordNoise'/f'{d}_{seed}_{mode}_noise.csv',**key,
                name='lorenz',n=20000,draw=451176)
    exactly(data,'arm',('difference','residual'),key)
    shared(data,tuple(k for k in data[0] if k.startswith(('h_','phase1_'))),key)
    for r in data:
        a, = subset(out['split'],**key,arm=r['arm'])
        check(a['k']==r['k'] and close(a['hard'],r['hard_clean']),key)
        for part in ('span','complement','full'):
            check(0<=int(r[part+'_flips'])<=int(r['n']) and 0<=float(r[part+'_tv'])<=1,key)
        for field in ('h','phase1','hard'):
            check(close(r[field+'_ratio'],float(r[field+'_complement_gain'])/
                         float(r[field+'_span_gain'])),key)
    out['noise'].extend(data)


def screen(src,out,ref):
    rows = take(src/'chordScreenFit'/'screen.csv')
    old = take(ref/'sector_screen.csv')
    for r in rows:
        check(0<=int(r['reversed'])<=int(r['quarter'])<=int(r['half'])<=int(r['pairs']),r)
    actual = subset(rows,name='lorenz')
    check(len(rows)==len(old)+len(actual) and len(actual)==144,'screen')
    for row in old:
        r, = subset(rows,**{k:row[k] for k in ('name','seed','expert')})
        check(r['points']==row['points'] and r['reversed']==row['conflicts'],row)
    for row in subset(out['training'],arm='residual'):
        part = subset(actual,**{k:row[k] for k in ('seed','data_seed','mode')})
        exactly(part,'expert',map(str,range(8)),row)
        shared([*part,row],('observations',),row)
        check(sum(int(r['reversed']) for r in part)==int(row['conflicts']),row)
        check(sum(int(r['reversed'])>0 for r in part)==int(row['splits']),row)
    out['screen'].extend(rows)


def margin_trial(src,out,d,seed,mode):
    label = dict(data_seed=d,seed=seed,mode=mode)
    g = subset(out['screen'],**label,name='lorenz')
    added = sum(int(r['reversed'])==0<int(r['quarter']) for r in g)
    reference, = subset(out['training'],**label,arm='residual')
    fits = take(src/'chordMargin'/f'{d}_{seed}_{mode}_margin.csv',**label,added=added,
                k=int(reference['k'])+added,steps=3000 if added else 0,batch=128 if added else 0)
    exactly(fits,'arm',MARGIN,label)
    shared(fits,('parameters','k'),label)
    shared([*fits,reference],('observations',),label)
    out['margin_training'].extend(fits)
    meta = {r['arm']:r for r in [*fits,reference]}
    audit(src,out,None,d,seed,mode,HOLDOUT,meta,'margin_')
    if (d,seed,mode)==(452002,17,'diffusion'):
        audit(src,out,None,d,seed,mode,TEST,meta,'margin_')
    if mode=='diffusion':
        for arm in MARGIN:
            batch = take(src/'chordMarginGen'/f'{d}_{seed}_{arm}_samples.csv',name='lorenz',
                         data_seed=d,seed=seed,arm=arm,n=5000,steps=100,recalibrated=1)
            check(len(batch)==len(PAIRS) and {(r['draw'],r['mode']) for r in batch}==PAIRS,arm)
            for r in batch:
                readout(r,arm)
                base, = subset(out['samples'],data_seed=d,seed=seed,arm='residual',
                               mode=r['mode'],draw=r['draw'])
                shared([r,base],('initial','steps','n','switch'),label)
                check(int(r['parameters'])-int(base['parameters'])==
                      int(meta[arm]['parameters'])-int(reference['parameters']),label)
                check(float(r['w1'])>=0 and (added or close(r['w1'],base['w1'])),label)
            out['margin_samples'].extend(batch)


def margins(src,out):
    previous = {r['tracks'] for r in out['split']}
    for d in DATA:
        for seed in SEEDS:
            for mode in MODES:
                margin_trial(src,out,d,seed,mode)
        fresh = subset(out['margin_split'],data_seed=d,test_seed=HOLDOUT)
        shared(fresh,('tracks',),d)
        check(fresh[0]['tracks'] not in previous,d)
        previous.add(fresh[0]['tracks'])


def replay(src,out):
    for batch in (TEST,HOLDOUT):
        key = dict(data_seed=452002,seed=17,test_seed=batch)
        data = take(src/'chordWitness'/f'{batch}_witness.csv',**key)
        ref, = subset(out['margin_split'],**key,mode='diffusion',arm='residual')
        pairs = defaultdict(list)
        for r in data:
            pairs[r['expert'],r['first'],r['second']].append(r)
        check(len(pairs)==int(ref['top_over10'])+int(ref['top_recovered_over10']),key)
        check(sum(int(g[0]['retry']) for g in pairs.values())==int(ref['top_recovered_over10']),key)
        for group in pairs.values():
            if group[0]['confirmed']=='0':
                exactly(group,'arm',['unconfirmed'],key)
                continue
            exactly(group,'arm',('difference','residual',*MARGIN),key)
            shared(group,('point','distance','decoded','hermite','confirmed','retry'),key)
            r, = subset(group,arm='residual')
            check(r['src']==r['dst']==r['expert'] and float(r['decoded'])<1.e-8,key)
            for r in group:
                ok = (r['src']!=r['dst'] and r['shared']=='0' and
                      max(float(r['left']),float(r['right']))<.05)
                check(int(r['isolated'])==int(ok),key)
        out['witness'].extend(data)


def reference(src,out,d):
    data = take(src/'chordRef'/f'd{d}_reference.csv',data_seed=d,seed=1,arm='v7')
    exactly(data,'test_seed',map(str,(TEST,HOLDOUT)),d)
    old = subset(out['v7'],data_seed=d)
    a, = subset(data,test_seed=TEST)
    b, = subset(data,test_seed=HOLDOUT)
    shared([*old,*data],('observations','parameters'),d)
    shared([a,*old],('tracks','switches','fail'),d)
    for r in old:
        check(close(r['nrmse'],a[r['mode']]),d)
    held = subset(out['margin_split'],data_seed=d,test_seed=HOLDOUT)
    shared([b,*held],('tracks',),d)
    out['reference'].extend(data)


def anchor(src,out,d,seed):
    key = dict(data_seed=d,seed=seed,mode='diffusion')
    ref, = subset(out['training'],**key,arm='residual')
    fits = {}
    for arm in AIM:
        r, = take(src/'chordFit'/f'd{d}'/'diffusion'/f's{seed}'/(arm+'.csv'),**key,arm=arm)
        shared([r,ref],('observations','steps','batch','k','parameters','splits','conflicts',
                        'gate','candidates','graph','edges'),key)
        fits[arm] = r
        out['aim_training'].append(r)
        batch = take(src/'chordAimGen'/f'{d}_{seed}_{arm}_samples.csv',data_seed=d,
                     seed=seed,arm=arm,n=5000,steps=100,recalibrated=1)
        check(len(batch)==len(PAIRS) and {(r['draw'],r['mode']) for r in batch}==PAIRS,arm)
        for row in batch:
            readout(row,arm)
            base, = subset(out['samples'],data_seed=d,seed=seed,arm='residual',
                           mode=row['mode'],draw=row['draw'])
            shared([row,base],('initial','switch','parameters','n','steps'),key)
            check(float(row['w1'])>=0,key)
        out['aim_samples'].extend(batch)
    audit(src,out,None,d,seed,'diffusion',TEST,fits,'aim_')
    before, = subset(out['split'],**key,test_seed=TEST,arm='difference')
    after, = subset(out['aim_split'],**key,test_seed=TEST,arm='difference')
    check(before==after,key)
    baseline = subset(out['seams'],**key,test_seed=TEST,arm='residual')
    for g in baseline:
        part = subset(out['aim_seams'],**key,test_seed=TEST,group=g['group'],domain=g['domain'])
        shared([g,*[t for t in part if t['arm'] in AIM]],('switch_digest','valid','switches'),key)
    for r in subset(out['charts'],**key,test_seed=TEST,arm='residual'):
        same = subset(out['aim_charts'],**key,test_seed=TEST,expert=r['expert'])
        shared([r,*[t for t in same if t['arm'] in AIM]],
               ('points','segments','pairs','parent','owners','components','largest'),key)


def weights(src,out,d,seed):
    key = dict(data_seed=d,seed=seed)
    data = take(src/'chordSoft'/f'{d}_{seed}_soft.csv',**key)
    check(len(data)==12,key)
    for test in (0,HOLDOUT):
        target = subset(data,test_seed=test)
        shared(target,('observations','n'),key)
        check(int(target[0]['n'])==(5000 if test==0 else 20000),key)
        for arm in ('residual','quarter'):
            g = subset(target,arm=arm)
            exactly(g,'policy',('raw','linear','quadratic'),key)
            shared(g,('hard','k','overlap','logits'),key)
            raw, = subset(g,policy='raw')
            ref, = subset(out['margin_split'],**key,mode='diffusion',test_seed=HOLDOUT,arm=arm)
            if test:
                check(raw['observations']==ref['tracks'] and raw['overlap']==ref['overlap']
                      and all(close(raw[k],ref[k]) for k in ('hard','soft')),key)
            for r in g:
                mse = float(r['inside'])**2+float(r['outside'])**2+float(r['cross'])
                check(close(mse,float(r['soft'])**2) and 0<=float(r['outer_weight'])<=1,key)
    out['soft'].extend(data)
    for arm in ('linear','quadratic','timed'):
        folder = 'chordTimedGen' if arm=='timed' else 'chordSoftGen'
        batch = take(src/folder/f'{d}_{seed}_{arm}_samples.csv',**key,
                     n=5000,name='lorenz',arm=arm,steps=100,recalibrated=1)
        check(len(batch)==len(PAIRS) and {(r['draw'],r['mode']) for r in batch}==PAIRS,arm)
        for row in batch:
            readout(row,arm)
            ref, = subset(out['margin_samples'],**key,arm='quarter',mode=row['mode'],draw=row['draw'])
            shared([row,ref],('initial','switch','parameters','steps','n'),key)
            check(float(row['w1'])>=0,key)
        out['soft_samples'].extend(batch)


def coefficients(rows):
    # The existing secant, position and derivative columns describe the base loss.
    for r in rows:
        arm = r['arm']
        probe = 'chord' if arm in ('local',*AIM) else ('plane' if arm in ('plane','guard') else '')
        tail = arm in ('tail','guard')
        r.update(extra_secant=.01 if arm=='double' else 0,direction=probe,
                 endpoint_direction=.0025 if probe and arm!='aim' else 0,
                 mean_direction=.0025 if arm in AIM else 0,
                 tail_weight=4 if tail else 0,tail_threshold=.025 if tail else 0)


def collect(src,dest,base=HERE/'results'):
    old = take(base/'sector_transfer.csv')
    paired = (take(base/'join_samples.csv'),take(base/'sector_split_samples.csv'))
    out = defaultdict(list)
    for d in DATA:
        for seed in SEEDS:
            for mode in MODES:
                fits = training(src,out,base,d,seed,mode)
                if d==1 and mode=='diffusion':
                    audit(src,out,old,d,seed,mode,KNOWN,fits)
                for test in (TEST,FRESH):
                    audit(src,out,old,d,seed,mode,test,fits)
                noise(src,out,d,seed,mode)
                if mode=='diffusion':
                    generation(src,out,paired,d,seed,fits)
        v7(src,out,d)
    consistency(out)
    shared(out['noise'],('initial','n','draw','test_seed'),'noise')
    for d in DATA:
        shared(subset(out['noise'],data_seed=d),('radius',),d)
    screen(src,out,base)
    margins(src,out)
    replay(src,out)
    for d in DATA:
        reference(src,out,d)
        for seed in SEEDS:
            anchor(src,out,d,seed)
            weights(src,out,d,seed)
    controls(src,out,base)
    aim_controls(src,out,base)
    for key in ('training','surface_training','ks_training'):
        for prefix in ('','aim_'):
            coefficients(out[prefix+key])
    dest.mkdir(exist_ok=True,parents=True)
    for name,data in out.items():
        table(dest/f'chord_transfer_{name}.csv',data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    args = p.parse_args()
    collect(args.source,args.dest)
