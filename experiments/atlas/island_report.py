"""Verify matched cohorts, gates, existing witnesses and a fresh holdout."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

from chord_transfer_report import partitions
import island_surface_report as surface
from join_report import HERE,close
from origin_report import DRAWS,MODES,SEEDS,check,exactly,shared,take
from report import rows,table
from sector_report import subset

DATA = (1,452001,452002)
ARMS = ('quarter','continue','axis','island')
TEST = (451177,451178)


def validate_scan(batch,old):
    key = ('data_seed','mode','seed','arm','expert')
    expected = {tuple(r[k] for k in key):r for r in old}
    settings = list(product(('candidate','accurate','top'),('train','original','pooled'),('4','8','16','32')))
    idx = surface.index(batch,(*key,'domain','cohort','k'),
                        (p+q for p in expected for q in settings),'graph scans')
    for p,r in expected.items():
        for domain,keys in [('candidate',('points','components','largest')),
                            ('top',('owners','owner_components','owner_largest'))]:
            ref = idx[p+(domain,'original','8')]
            check([r[k] for k in keys]==[ref[k] for k in ('points','components','largest')],p)
        for domain in ('candidate','top','accurate'):
            base = idx[p+(domain,'original','8')]
            size,anchor = int(base['points']),int(base['largest'])
            for cohort in ('original','pooled'):
                prev = None
                for k in ('4','8','16','32'):
                    row = idx[p+(domain,cohort,k)]
                    check(0<=int(row['retained'])<=int(row['original'])==anchor,p)
                    check(0<=int(row['joined'])<=int(row['outside'])==size-anchor,p)
                    if prev:
                        check(prev['points']==row['points'] and
                              int(prev['components'])>=int(row['components']),p)
                    prev = row
                    if cohort=='original' and k!='4':
                        check(int(row['retained'])==anchor,p)


def training(src,out,key):
    d,m,s = key.values()
    root = src/'islandFit'/f'd{d}'/m/f's{s}'
    screen = take(root/'screen.csv')
    exactly(screen,'expert',map(str,range(len(screen))),root)
    check(sum(int(r['owners']) for r in screen)==5000,root)
    for r in screen:
        check(int(r['selected'])==int(int(r['second'])>=16),root)
    out['screen'].extend(dict(**key,**r) for r in screen)
    count = sum(int(r['selected']) for r in screen)
    fits = take(root/'training.csv',**key,triggered=int(count>0))
    exactly(fits,'arm',ARMS,root)
    shared(fits,('observations',),root)
    data = {r['arm']:r for r in fits}
    shared([data['quarter'],data['continue']],('gate','k','parameters'),root)
    for r in fits:
        n = count if r['arm'] in ARMS[2:] else 0
        check(int(r['k'])==len(screen)+n and int(r['head_steps'])==2000*bool(n),root)
        check(int(r['steps'])==3000*(count>0 and r['arm']!='quarter'),root)
    shared([data['axis'],data['island']],('k','parameters','steps','head_steps'),root)
    out['training'].extend(fits)
    return data,bool(count)


def audit(src,out,key,test,fits,split):
    d,m,s = key.values()
    root = src/'islandAudit'/f'd{d}'/m/f's{s}'/f'test{test}'
    arms = ARMS if split else ARMS[:1]
    groups = {}
    for suffix in ('split','charts','seams'):
        data = take(root/f'lorenz_{s}_{suffix}.csv',seed=s)
        check(set(r['arm'] for r in data)==set(arms),root)
        groups[suffix] = data
        out[suffix].extend(dict(data_seed=str(d),mode=m,test_seed=str(test),**r) for r in data)
    summary = groups['split']
    exactly(summary,'arm',arms,root)
    shared(summary,('tracks','frames','parent_switches','original','forced_original'),root)
    base, = subset(summary,arm='quarter')
    identities = set()
    for r in summary:
        arm,k = r['arm'],int(r['k'])
        check(int(fits[arm]['k'])==k and float(r['parent_delta'])<=1.e-10,root)
        charts = subset(groups['charts'],arm=arm)
        exactly(charts,'expert',map(str,range(k)),root)
        check(int(r['frames'])==20000==sum(int(q['owners']) for q in charts),root)
        check(int(r['points'])==sum(int(q['points']) for q in charts),root)
        check(0<=int(r['double_ok'])<=min(int(r['overlap']),int(r['covered']))<=20000,root)
        check(int(r['overlap'])>=int(base['overlap']),root)
        for prefix,field in [('top_','top'),('','hermite')]:
            keep = int(r[prefix+'kept'])
            check(keep+int(r[prefix+'lost'])==int(base[field]),root)
            check(keep+int(r[prefix+'new'])==int(r[field]),root)
            check(0<=int(r[prefix+'recovered_over10'])<=int(r[prefix+'recovered'])
                  <=int(r[prefix+'lost']),root)
        identities.add(partitions(subset(groups['seams'],arm=arm),r)[1])
    check(len(identities)==1,root)
    if test==TEST[0] and (root/'replay.csv').exists():
        out['replay'].extend(take(root/'replay.csv',**key,test_seed=test))
    return {r['arm']:r for r in summary}


def endpoints(src,out,key,fresh,split):
    d,m,s = key.values()
    path = src/'islandRec'/f'{d}_{s}_{m}_reconstruction.csv'
    rec = take(path,**key,n=20000,test_seed=TEST[1],triggered=int(split))
    idx = surface.index(rec,('arm','policy'),product(ARMS,('raw','timed')),path)
    for arm in ARMS:
        raw,timed = idx[arm,'raw'],idx[arm,'timed']
        shared([raw,timed],('observations','hard','logits','k','overlap'),path)
        base = fresh[arm if split else 'quarter']
        check(raw['observations']==base['tracks'] and raw['overlap']==base['overlap'],path)
        check(all(close(raw[k],base[k]) for k in ('hard','soft')),path)
        check(raw['reuse']==('quarter' if not split and arm!='quarter' else ''),path)
    out['reconstruction'].extend(rec)
    if m!='diffusion':
        return
    samples = take(src/'islandGen'/f'{d}_{s}_samples.csv',data_seed=d,seed=s,policy='timed',
                   n=5000,steps=100,triggered=int(split))
    surface.index(samples,('arm','mode','draw'),product(ARMS,('soft','hard'),map(str,DRAWS)),path)
    shared(samples,('switch',),path)
    for r in samples:
        check(max(abs(float(r[k])) for k in ('soft_delta','hard_delta'))<=1.e-6,path)
    out['samples'].extend(samples)

def validate_replay(records,old):
    keys = ('data_seed','mode','seed','expert','first','second')
    expected = {(r['data_seed'],r['mode'],r['seed'],r['expert'],r['top_first'],r['top_second']):r
                for r in old if r['arm']=='quarter' and r['confirmed']=='1'}
    data = surface.index(records,(*keys,'arm'),((*p,a) for p in expected for a in ARMS),'replay')
    for key,r in expected.items():
        fixed = [data[key+(a,)] for a in ARMS]
        shared(fixed,('point','distance','u','v'),key)
        first = fixed[0]
        check(first['src']==first['dst']==r['expert'] and float(first['code_gap'])<1.e-10,key)
        check(close(first['distance'],r['restart_distance']),key)
        for q in fixed:
            split = q['src']!=q['dst'] and q['shared']=='0'
            check(int(q['separated'])==split and
                  int(q['isolated'])==(split and max(float(q['left']),float(q['right']))<.05),key)


def validate_follow(data,charts):
    keys = ('data_seed','test_seed','mode','seed','expert')
    ref = {tuple(map(str,(r[k] for k in keys))):r for r in charts if r['arm']=='quarter'}
    idx = surface.index(data,(*keys,'arm'),
                        ((*p,a) for p in ref for a in ('quarter','axis','island')),'follow')
    for p,r in ref.items():
        for arm in ('quarter','axis','island'):
            q = idx[p+(arm,)]
            check(int(q['main'])==int(r['largest']) and
                  int(q['main'])+int(q['rest'])==int(r['points']),p)
            check(0<=int(q['accurate'])<=int(q['separated'])<=int(q['pairs'])
                  ==int(q['main'])*int(q['rest']),p)
            if int(q['children'])==1:
                check(q['separated']=='0',p)


def restart(src,sf,out,base):
    prior = rows(base/'join_geometry.csv')
    for name,s in product(surface.SURFACES,SEEDS):
        key = dict(name=name,seed=s)
        first, = subset(sf['training'],**key,mode='diffusion',arm='difference')
        folder = src/'islandRestart'/name/'diffusion'/f's{s}'
        if not int(first['selected']):
            check(not folder.exists(),folder)
            continue
        checks = take(folder/'screen.csv')
        exactly(checks,'expert',map(str,range(8)),folder)
        out['restart_screen'].extend(dict(**key,**r) for r in checks)
        rec = take(folder/'reconstruction.csv',**key,n=65536,arm='restart')
        exactly(rec,'policy',('raw','timed'),folder)
        raw, = subset(rec,policy='raw')
        ref, = subset(prior,**key,arm='difference',grid=96,allocated=8,data_seed=1)
        check(all(close(raw[k],ref[k]) for k in ('soft','hard','hard_max','soft_max')),key)
        high, = take(folder/'geometry.csv',**key,arm='restart',grid=192,allocated=8,data_seed=1)
        check(all(close(raw[k],high[k]) for k in ('soft','hard','hard_max','soft_max')),key)
        details = take(folder/'charts.csv',**key,arm='restart',grid=192)
        for domain in 'AU':
            charts = subset(details,domain=domain)
            check(len(charts)==int(high[domain+'_active']),key)
            for field in ('vertices','overlap_pairs','over10','outside_largest'):
                check(sum(int(c[field]) for c in charts)==int(high[domain+'_'+field]),key)
        out['restart_charts'].extend(details)
        out['restart_geometry'].append(high)
        shared([*rec,*subset(sf['reconstruction'],**key,sample_set='scan')],('observations',),key)
        out['restart_reconstruction'].extend(rec)
        batch = take(folder/'samples.csv',**key,n=5000,steps=100,arm='restart',policy='timed')
        surface.index(batch,('mode','draw'),product(('soft','hard'),map(str,DRAWS)),folder)
        for r in batch:
            check(max(abs(float(r[k])) for k in ('soft_delta','hard_delta'))<1.e-5,key)
        out['restart_samples'].extend(batch)


def collect(src,dest,base=HERE/'results'):
    dest.mkdir(exist_ok=True,parents=True)
    out = defaultdict(list)
    old = [r for r in rows(base/'chord_transfer_margin_charts.csv')
           if r['test_seed']==str(TEST[0]) and r['arm'] in ('difference','quarter')]
    for d in DATA:
        for prefix in ('train','d'):
            out['scan'].extend(take(src/'islandScan'/f'{prefix}{d}.csv',data_seed=d))
        for t in TEST:
            out['follow'].extend(take(src/'islandFollow'/f'd{d}_{t}.csv',data_seed=d,test_seed=t))
        comparison = take(src/'islandRef'/f'd{d}_reference.csv',data_seed=d,arm='v7',seed=1)
        exactly(comparison,'test_seed',['451174','451178'],d)
        for mode,s in product(MODES,SEEDS):
            key = dict(data_seed=d,mode=mode,seed=s)
            fits,split = training(src,out,key)
            for t in TEST:
                scores = audit(src,out,key,t,fits,split)
                if t==TEST[1]:
                    endpoints(src,out,key,scores,split)
                    shared([comparison[-1],scores['quarter']],('tracks',),key)
                    shared([comparison[-1],fits['quarter']],('observations',),key)
                else:
                    saved = subset(old,**key,arm='quarter')
                    current = subset(out['charts'],**key,arm='quarter',test_seed=t)
                    exactly(current,'expert',[r['expert'] for r in saved],key)
                    for a,b in zip(current,saved):
                        shared([a,b],('expert','points','components','largest','owners','top','hermite'),key)
        out['reference'].extend(comparison)
    out['example'] = take(src/'islandFollow'/'example.csv')
    check(len(out['example'])==3185 and len({r['point'] for r in out['example']})==3185,'example')
    validate_scan(out['scan'],old)
    validate_replay(out['replay'],old)
    validate_follow(out['follow'],out['charts'])
    sf = surface.collect(src,dest)
    extra = surface.collect_transfer(src,dest)
    restart(src,sf,out,base)
    for name,s in product(('klein','torus'),SEEDS):
        key = dict(name=name,seed=s)
        cycles = take(src/'islandCycle'/f'{name}_{s}.csv',**key,grid=192,probes=4096)
        for arm in ('difference','quarter','axis','island','restart'):
            k = 8
            if arm!='restart':
                source = sf if arm in ('difference','quarter') else extra
                fit, = subset(source['training'],**key,mode='diffusion',arm=arm)
                k = int(fit['k'])
            group = subset(cycles,arm=arm)
            exactly(group,'expert',map(str,range(k)),key)
            check(all(int(c['top'])==(float(c['minimum'])>0) and
                      int(c['band'])==(float(c['minimum'])>-.5) for c in group),key)
        out['cycles'].extend(cycles)
    case = take(src/'islandCycle'/'klein_case.csv')
    first,second = subset(case,kind='root')
    check(all(float(r['margin'])>0 for r in (first,second)) and
          sum((float(first[k])-float(second[k]))**2 for k in 'ab')<1.e-20,'Klein roots')
    out['klein_case'] = case
    for arm in ('difference','quarter','island','restart'):
        trace = take(src/'islandTrace'/f'{arm}.csv',arm=arm,seed=23,name='torus',draw=20261129)
        check(len(trace)==500,arm)
        for clock in ('trained','late','global'):
            for mode in (('soft',) if clock=='global' else ('soft','hard')):
                batch = subset(trace,clock=clock,mode=mode)
                exactly(batch,'step',map(str,range(1,101)),arm)
                shared(batch,('initial','maximum','over10','switch','worst','w1_lower'),arm)
                if clock=='trained':
                    source = (extra['samples'] if arm=='island' else
                              out['restart_samples'] if arm=='restart' else sf['samples'])
                    original, = subset(source,arm=arm,seed=23,mode=mode,name='torus',draw=20261129)
                    shared([original,*batch],('initial','switch'),arm)
                    check(close(batch[-1]['w1'],original['w1']),arm)
        out['trace'].extend(trace)
    for name,d in [('lorenz',i) for i in DATA]+[(n,1) for n in surface.SURFACES]:
        stress = take(src/'islandStress'/f'{name}_{d}.csv',name=name,data_seed=d)
        surface.index(stress,('seed','k'),product(map(str,SEEDS),('4','8')),name)
        training_set = (subset(out['training'],data_seed=d) if name=='lorenz'
                        else subset(sf['training'],name=name))
        shared([*stress,*training_set],('observations',),name)
        for item in stress:
            check(int(item['accepted'])==(float(item['worst'] or 'inf')<=.1),name)
        out['stress'].extend(stress)
    all_draws = [*out['samples'],*sf['samples'],*extra['samples'],*out['restart_samples'],
                 *rows(base/'chord_transfer_v7.csv'),
                 *subset(rows(base/'origin_generation.csv'),model='v7')]
    for draw in DRAWS:
        shared(subset(all_draws,draw=draw),('initial','steps','n'),draw)
    for name,batch in out.items():
        table(dest/f'island_{name}.csv',batch)
    return out


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    args = p.parse_args()
    collect(args.source,args.dest)
