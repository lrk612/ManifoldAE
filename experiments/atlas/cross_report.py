"""Validate and join decoder-only trials against their exact starting checkpoints."""
import argparse
import math
from pathlib import Path

from origin_report import DRAWS, SEEDS, NAMES, take, exactly, shared, check
from report import table

HERE = Path(__file__).resolve().parent
ARMS = ('continuation','position','derivative','interior')


def unique(src,pattern,filename):
    paths = list(src.glob(pattern+'/'+filename))
    check(len(paths)==1,(pattern,filename))
    return paths[0]


def controls(batch,context):
    exactly(batch,'arm',ARMS,context)
    shared(batch,['steps','batch','source','train_pairs','pair_hash','gate_hash','coord_hash',
                  'train_edges','data_seed'],context)
    check(all(int(batch[0][k])>0 for k in ('train_pairs','train_edges')),context)


def audits(batch,start,context):
    exactly(batch,'arm',('start',*ARMS),context)
    fixed = ['ordered_pairs','ordered_triples','U_overlap_points','A_pair_opportunities',
             'U_pair_opportunities','U_pl_pass','U_sigma_min','U_overlap_pairs','seam_edges']
    shared(batch,fixed,context)
    before, = [r for r in batch if r['arm']=='start']
    for k in ['soft','hard','seam_c1_p95','seam_cycle_jac_max','seam_transition_c1_p95',*fixed[2:]]:
        check(math.isclose(float(before[k]),float(start[k]),rel_tol=1.e-8,abs_tol=1.e-10),(context,k))
    for r in batch:
        check(0<=int(r['outside'])<=int(r['ordered_pairs']),(context,'outside'))
        check(int(r['ordered_pairs'])>=2*int(r['U_overlap_points']),(context,'pairs'))


def paired(batch,reference,context,arms=ARMS):
    all_rows = list(batch)
    for r in reference:
        all_rows.append(dict(arm='start',**{k:v for k,v in r.items() if k!='stage'}))
    key = lambda r:(r['arm'],r['mode'],int(r['draw']))
    check(sorted(map(key,all_rows))==sorted((a,m,d) for a in ('start',*arms)
                                         for m in ('soft','hard') for d in DRAWS),context)
    shared(all_rows,['switch','n','steps','parameters'],context)
    for draw in DRAWS:
        shared([r for r in all_rows if int(r['draw'])==draw],['initial'],context)
    for r in all_rows:
        check(float(r['soft_delta'])<1.e-5 and 0<float(r['w1'])<math.inf,context)
    return all_rows


def domains(records,geometry,context):
    for grid in (96,192):
        for region in ('tie','band'):
            rows = [r for r in records if int(r['grid'])==grid and r['region']==region]
            exactly(rows,'arm',('start',*ARMS),context)
            shared(rows,['checks','core','outer','third','width'],context)
            for r in rows:
                n = int(r['checks'])
                check(0<=int(r['outside'])<=n and n>0,context)
                check(0<=int(r['both_bad'])<=min(int(r['outside']),int(r['across_bad'])),context)
                if grid==96:
                    g, = [v for v in geometry if v['arm']==r['arm']]
                    if region=='tie':
                        check(n==2*int(g['seam_edges']),context)
                    else:
                        check(n==int(g['ordered_pairs']) and r['outside']==g['outside'],context)
    check(len(records)==20,context)


def flow(src):
    tracks,edges,samples,training,boundaries = [],[],[],[],[]
    for seed in (1,*SEEDS):
        arms = ('v7',) if seed==1 else ('start',*ARMS)
        if seed!=1:
            trials = take(src/'crossFlow'/f'lorenz_{seed}_train.csv',seed=seed,name='lorenz',
                          steps=3000,batch=128)
            controls(trials,seed)
            training.extend(trials)
        rows = take(src/'crossTracks'/f'tracks_{seed}.csv',seed=seed,frames=2000)
        links = take(src/'crossTracks'/f'edges_{seed}.csv',seed=seed)
        boundary = take(src/'crossBoundary'/f'boundary_{seed}.csv',seed=seed)
        check(len(boundary)==2*len(arms),seed)
        shared(boundary,['inside','switches'],seed)
        boundaries.extend(boundary)
        check(len(rows)==10*len(arms),seed)
        reference = None
        for arm in arms:
            batch = [r for r in rows if r['arm']==arm]
            exactly(batch,'path',map(str,range(10)),(seed,arm))
            current = [r for r in links if r['arm']==arm]
            cuts = [r for r in boundary if r['arm']==arm]
            exactly(cuts,'policy',['line','hermite'],(arm,seed))
            for r in cuts:
                check(int(r['valid'])+int(r['interrupted'])==int(r['switches'])==len(current),(seed,arm))
                check(int(r['fail'])==sum(float(e['both'])>.05 for e in current),(seed,arm))
            keys = [(r['path'],r['index'],r['src'],r['dst']) for r in current]
            check(len(keys)==len(set(keys)) and all(0<=int(k)<1999 and i!=j
                                                      for _,k,i,j in keys),(arm,seed))
            for r in batch:
                check(sum(e['path']==r['path'] for e in current)==int(r['switches']),(arm,r['path']))
            if reference is None:
                reference = keys
            check(reference==keys,(seed,arm,'changed switches'))
            draws = take(src/'crossDraws'/f'{arm}_{seed}.csv',arm=arm,seed=seed,n=5000,steps=100)
            for m in ('soft','hard'):
                exactly([r for r in draws if r['mode']==m],'draw',map(str,DRAWS),(arm,m))
            check(len(draws)==6 and all(float(r['soft_delta'])<1.e-5 and float(r['w1'])>0
                                         for r in draws),(seed,arm))
            samples.extend(draws)
        check(sum(r['seed']==str(seed) for r in samples)==6*len(arms),seed)
        shared([r for r in samples if r['seed']==str(seed)],['switch'],seed)
        tracks.extend(rows)
        edges.extend(links)
    shared(tracks+edges+boundaries,['tracks','radius'],'observations')
    for draw in DRAWS:
        shared([r for r in samples if r['draw']==str(draw)],['initial'],draw)
    # Retain raw edges beside the checkpoints. Publish per-model quantiles
    # and worst locations without duplicating the trajectory hashes on every edge.
    import numpy as np
    stats = []
    for seed in (1,*SEEDS):
        for arm in (('v7',) if seed==1 else ('start',*ARMS)):
            group = [r for r in edges if r['arm']==arm and int(r['seed'])==seed]
            counts = dict(seed=seed,arm=arm,edges=len(group),
                          both_ok=sum(float(r['both'])<=.05 for r in group),
                          across_ok=sum(float(r['across'])<=.05 for r in group))
            for field in ('gap','both','c1','identity','across','transition_c1'):
                values = [float(r[field]) for r in group]
                if values:
                    point = group[int(np.argmax(values))]
                    counts[field+'_p95'] = float(np.quantile(values,.95))
                    counts[field+'_max'] = max(values)
                    for k in ('path','index','src','dst'):
                        counts[field+'_'+k] = point[k]
            stats.append(counts)
    return [('flow_train',training),('flow_tracks',tracks),('flow_edges',stats),
            ('flow_samples',samples),('flow_boundary',boundaries)]


def collect(src,dest,ref=HERE/'results'):
    original = [r for r in take(ref/'origin_align.csv') if r['mode']=='diffusion' and r['arm']=='original']
    adapted = [r for r in take(ref/'origin_adapted.csv') if r['mode']=='diffusion' and r['stage']=='original']
    split = [r for r in take(ref/'origin_strong.csv') if r['stage']=='original']
    inputs = take(ref/'origin_training.csv')
    train,geometry,generation,domain,matched = [],[],[],[],[]
    for seed in (*SEEDS,29):
        for name in NAMES:
            base = f'{name}_{seed}'
            data_seed = 31 if seed==29 else 1
            params = dict(name=name,seed=seed,data_seed=data_seed)
            def merged(pattern,kind,**kw):
                filename = base+'_'+kind+'.csv'
                return take(unique(src,pattern,filename),**kw)+take(src/'crossGuard'/filename,**kw)
            def matches(r):
                return r['name']==name and int(r['seed'])==seed
            trials = merged('crossInv*','train',**params,steps=3000,batch=128)
            controls(trials,base)
            use_graph = any(map(matches,adapted))
            source = 'originGraphFit' if use_graph else 'originAlign'
            check(trials[0]['source']==f'{source}/original/transfer/diffusion/s{seed}',base)
            train.extend(trials)
            rows = merged('crossEval*','eval',**params,grid=96,mesh_points=9216,scan_points=65536)
            start, = filter(matches,adapted if use_graph else original)
            audits(rows,start,base)
            geometry.extend(rows)
            checks = take(src/'crossDomain'/f'{base}_domain.csv',**params)
            domains(checks,rows,base)
            domain.extend(checks)
            if seed!=29:
                samples = merged('crossGen*','sample',system=name,seed=seed,steps=100,n=5000)
                reference = [r for r in split if r['system']==name and int(r['seed'])==seed]
                folder = src/'crossMatched'
                control, = take(folder/f'{base}_train.csv',name=name,seed=seed,arm='v_loss',
                                steps=6000,adapter_steps=5000,batch=320,epochs=375,count=1875000)
                prior, = [r for r in inputs if matches(r) and r['probe']=='transfer'
                          and r['mode']=='diffusion' and r['stage']=='original']
                shared([control,prior],['observations','K'],base)
                shared([control,*reference],['switch'],base)
                match, = take(folder/f'{base}_eval.csv',**control,grid=96,scan_points=65536)
                check(match['allocated']==prior['K'] and prior['updates']==control['steps'],base)
                matched.append(match)
                samples.extend(take(folder/f'{base}_sample.csv',system=name,seed=seed,n=5000,steps=100,arm='v_loss'))
                generation.extend(paired(samples,reference,base,(*ARMS,'v_loss')))
    dest.mkdir(parents=True,exist_ok=True)
    for name,records in [('training',train),('geometry',geometry),('generation',generation),
                         ('domain',domain),('matched',matched),*flow(src)]:
        table(dest/f'cross_{name}.csv',records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    args = p.parse_args()
    collect(args.source,args.dest)
