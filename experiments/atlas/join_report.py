"""Aggregate paired observations, switch positions and unconditional samples."""
import argparse
import math
from collections import defaultdict
from pathlib import Path

from origin_report import DRAWS, SEEDS, check, exactly, shared, take
from report import rows, table

HERE = Path(__file__).resolve().parent
SHAPES = ('circle','sphere','torus','mobius','klein')
MAIN = ('dual','secant','joint')
FLOW = ('dual','secant','transfer','joint','anchor','anchored')
PARTS = ('common','difference')
PAIRS = {(str(d),m) for d in DRAWS for m in ('soft','hard')}


def close(x,y):
    return math.isclose(float(x),float(y),rel_tol=1.e-7,abs_tol=1.e-9)


def training(src,name,seed,arms):
    batch = []
    for arm in arms:
        tag = ('joinSplit' if arm in PARTS else 'joinLorenz') if name=='lorenz' else 'joinAtlas'
        if name!='lorenz' and arm=='difference':
            tag = 'joinDiff'
        r, = take(src/tag/f'{name}_{seed}_{arm}_train.csv',name=name,arm=arm,seed=seed,
                  data_seed=31 if seed==29 else 1)
        batch.append(r)
    shared(batch,('gate','graph','observations','edges','candidates','steps','batch'),name)
    for r in batch:
        check(r['steps']=='3000' and r['batch']=='128' and int(r['edges'])>0,r)
        check(bool(r['bank'])==bool(int(r['retain'])),r)
    noisy = [r for r in batch if r['bank']]
    if noisy:
        shared(noisy,('clock','bank'),name)
    return batch


def sample(src,name,seed,arm,recal,reference):
    if name!='lorenz' and arm=='difference':
        tag = 'joinDiffCal' if recal else 'joinDiffDraw'
    elif arm in PARTS:
        tag = 'joinPartCal' if recal else 'joinPartDraws'
    else:
        tag = 'joinCal' if recal else 'joinDraws'
    path = src/tag/f'{name}_{seed}_{arm}_samples.csv'
    batch = take(path,name=name,seed=seed,arm=arm,recalibrated=int(recal),n=5000,steps=100)
    check(len(batch)==6 and {(r['draw'],r['mode']) for r in batch}==PAIRS,path)
    for r in batch:
        base = reference[name,str(seed),r['draw'],r['mode']]
        check(all(base[k]==r[k] for k in ('initial','switch','parameters')),path)
        check(base['w1']==r['start_w1'] and float(r['w1'])>=0,path)
        check(max(float(r[q]) for q in ('soft_delta','hard_delta'))<1e-5,path)
    return batch


def handoffs(batch,context):
    shared(batch,('seed','tracks','switches','valid','interrupted'),context)
    start, = [r for r in batch if r['arm']=='start']
    for r in batch:
        check(int(r['valid'])+int(r['interrupted'])==int(r['switches']),context)
        check(int(r['failed_owner'])<=int(r['fail'])<=int(r['switches']),context)
        if int(r['switches']):
            check(int(r['persistent'])+int(r['rescued'])==int(start['fail']),context)
            check(int(r['persistent'])+int(r['damaged'])==int(r['fail']),context)
            check(int(r['tie_fail'])<=int(r['valid']),context)


def trajectory(src,seed,ref,opt):
    batch = take(src/'joinTracks'/f'lorenz_{seed}_flow.csv',seed=seed)
    batch += take(src/'joinPartFlow'/f'lorenz_{seed}_flow.csv',seed=seed)
    exactly(batch,'arm',('start',*FLOW,*PARTS),seed)
    handoffs(batch,seed)
    # Recompute the previous dual experiment before interpreting new losses.
    base, = [r for r in rows(ref/'ability_bridge.csv') if int(r['seed'])==seed and r['arm']=='flex_dual']
    dual, = [r for r in batch if r['arm']=='dual']
    for k in ('edges','candidates','gate','graph','observations'):
        check(base[k]==opt[0][k],(seed,k))
    for k in ('switches','fail','tie_fail','soft','hard','c1_p95','velocity_gap_max'):
        check(close(base[k],dual[k]),(seed,k))
    return batch


def analytic(src,name,seed,arms,out):
    path = src/'joinGeometry'
    geo = take(path/f'{name}_{seed}_geometry.csv',name=name,seed=seed)
    geo += take(src/'joinDiffEval'/f'{name}_{seed}_geometry.csv',name=name,seed=seed,arm='difference')
    exactly(geo,'arm',('start',*arms),name)
    shared(geo,('allocated','grid','data_seed','seam_edges','ordered_pairs','A_pair_opportunities',
                'U_overlap_points','U_pair_opportunities','ordered_triples'),name)
    domain = take(path/f'{name}_{seed}_domain.csv',name=name,seed=seed)
    domain += take(src/'joinDiffEval'/f'{name}_{seed}_domain.csv',name=name,seed=seed,arm='difference')
    for grid in ('96','192'):
        for region in ('band','tie'):
            subset = [r for r in domain if r['grid']==grid and r['region']==region]
            exactly(subset,'arm',('start',*arms),name)
            shared(subset,('checks','third'),name)
            check(all(int(r['outside'])<=int(r['checks']) for r in subset),name)
    check(len(domain)==4*len(geo),name)
    out['geometry'].extend(geo)
    out['domain'].extend(domain)


def ks(src,out):
    protocol = {}
    cases = [('v7',1)]+[(m,s) for s in SEEDS for m in ('diffusion','clean')]
    for mode,seed in cases:
        path = src/'joinKSTest'
        name = f'ks_{mode}_{seed}'
        batch = take(path/f'{name}_flow.csv',mode=mode,seed=seed,n_test=1000,frames=1313)
        if mode=='v7':
            exactly(batch,'arm',('v7',),name)
        else:
            arms = (*MAIN,'anchored') if mode=='diffusion' else MAIN
            more = ('difference','calibrated') if mode=='diffusion' else ('difference',)
            extra = take(src/'joinKSExtra'/f'{name}_flow.csv',mode=mode,seed=seed,n_test=1000,frames=1313)
            exactly(extra,'arm',('start',*more),name)
            start, = [r for r in batch if r['arm']=='start']
            for r in extra:
                if r['arm']=='start':
                    check(all(close(r[k],start[k]) for k in ('soft_nrmse','hard_nrmse','switches','fail')),name)
                else:
                    batch.append(r)
            if mode=='diffusion':
                pair = {r['arm']:r for r in extra}
                for k in ('soft_nrmse','hard_nrmse','switches','fail','tie_fail','c1_p95'):
                    check(pair['difference'][k]==pair['calibrated'][k],(name,k))
            folder = src/'joinKS'/mode/f's{seed}'
            gate, = take(folder/'gate.csv',mode=mode,seed=seed,train_n=4096)
            opt = take(folder/'training.csv',mode=mode,seed=seed)
            opt += take(src/'joinKSExtra'/mode/f's{seed}'/'difference.csv',mode=mode,seed=seed)
            exactly(opt,'arm',(*arms,'difference'),name)
            shared(opt,('edges','gate','graph','batch','steps','observations','candidates'),name)
            check(opt[0]['observations']==gate['observations'] and opt[0]['gate']==gate['new'],name)
            out['ks_gate'].append(gate)
            out['ks_training'].extend(opt)
            exactly(batch,'arm',('original','start',*arms,*more),name)
            handoffs([r for r in batch if r['arm']!='original'],name)
        for r in batch:
            check(max(float(r[k]) for k in ('soft_delta','hard_delta'))<1.e-5,name)
        out['ks_flow'].extend(batch)
        if mode=='clean':
            continue
        sample_path = path/f'{name}_samples.csv'
        draws = take(sample_path,mode=mode,seed=seed,n=192,steps=100)
        if mode!='v7':
            same = {(r['draw'],r['readout']):r for r in draws if r['arm']=='start'}
            for r in take(src/'joinKSExtra'/f'{name}_samples.csv',mode=mode,seed=seed,n=192,steps=100):
                if r['arm']=='start':
                    base = same[r['draw'],r['readout']]
                    check(base['initial']==r['initial'] and close(base['w1'],r['w1']),name)
                else:
                    draws.append(r)
        shared(draws,('switch',),name)
        check(len(draws)==len(batch)*len(PAIRS),name)
        for r in batch:
            check({(t['draw'],t['readout']) for t in draws if t['arm']==r['arm']}==PAIRS,name)
        for r in draws:
            check(protocol.setdefault(r['draw'],r['initial'])==r['initial'],name)
            check(float(r['w1'])>=0,name)
        out['ks_samples'].extend(draws)
    for seed in SEEDS:
        pair = [r for r in out['ks_gate'] if int(r['seed'])==seed]
        shared(pair,('initial','rng','observations','train_n','nn'),seed)
    shared([r for r in out['ks_flow'] if r['mode']!='v7'],('center','scale','tracks'),'KS test')


def clean(src,seed,out):
    path = src/'joinClean'
    gate, = take(path/f'lorenz_{seed}_gate.csv',seed=seed,train_n=5000)
    opt = take(path/f'lorenz_{seed}_train.csv',seed=seed)
    expected = (*MAIN,'difference')
    exactly(opt,'arm',expected,seed)
    shared(opt,('gate','graph','observations','edges','candidates','steps','batch'),seed)
    check(opt[0]['observations']==gate['observations'] and gate['new']==opt[0]['gate'],seed)
    base = next(r for r in out['training'] if r['name']=='lorenz' and int(r['seed'])==seed)
    check(base['observations']==gate['observations'] and opt[0]['steps']==base['steps'],seed)
    flow = take(path/f'lorenz_{seed}_flow.csv',seed=seed)
    exactly(flow,'arm',('original','start',*expected),seed)
    handoffs([r for r in flow if r['arm']!='original'],seed)
    shared(flow+out['flow'],('tracks',),seed)
    out['clean_gate'].append(gate)
    out['clean_training'].extend(opt)
    out['clean_flow'].extend(flow)


def contacts(src,out):
    cases = [(m,s) for s in SEEDS for m in ('lorenz','lorenz_clean')]+[('v7',1)]
    cases += [(m,s) for s in SEEDS for m in ('diffusion','clean')]
    for mode,seed in cases:
        path = f'{mode}_{seed}_contacts.csv'
        group = take(src/'joinContacts'/path,mode=mode,seed=seed)
        if mode in ('diffusion','clean'):
            extra = take(src/'joinKSExtra'/path,mode=mode,seed=seed)
            group += [r for r in extra if r['arm']=='difference']
        if mode=='lorenz':
            arms = ('start',*FLOW,*PARTS)
        elif mode=='lorenz_clean':
            arms = ('original','start',*MAIN,'difference')
        else:
            arms = [r['arm'] for r in out['ks_flow'] if r['mode']==mode and
                    int(r['seed'])==seed and r['arm']!='calibrated']
        shared(group,('tracks',),path)
        k = 4 if mode=='v7' else 8
        check(len(group)==k*len(arms),path)
        for i in range(k):
            batch = [r for r in group if int(r['expert'])==i]
            exactly(batch,'arm',arms,path)
            shared([r for r in batch if r['arm']!='original'],('points','segments','pairs'),path)
            for r in batch:
                check(0<=int(r['top'])<=int(r['hermite'])<=int(r['chords'])<=int(r['pairs']),path)
                if mode.startswith('lorenz') and int(r['hermite']):
                    check(all(r[q+'_valid'] in ('0','1') for q in ('dense','restart')),path)
        out['contacts'].extend(group)


def witness(src,contacts):
    points = take(src/'joinWitness'/'witness.csv')
    check(len(points)==204,'Expected two 101-point curves plus the two roots')
    shared(points,('expert','seed'),'witness')
    hits = []
    for side in ('0','1'):
        part = [r for r in points if r['branch']==side]
        shared(part,('path','frame'),side)
        root, = [r for r in part if r['root']=='1']
        line = [r for r in part if r['root']=='0']
        check(len(line)==101 and all(close(r['fraction'],i/100) for i,r in enumerate(line)),side)
        check(float(root['margin'])>0,side)
        hits.append(root)
    a,b = hits
    match, = [r for r in contacts if r['mode']=='lorenz' and r['arm']=='difference'
              and r['seed']==a['seed'] and r['expert']==a['expert']]
    for method in ('dense','restart'):
        check(match[method+'_valid']==match[method+'_both_top']=='1',method)
        for hit,key,index in zip(hits,('u','v'),('first','second')):
            check(int(hit['path'])*2000+int(hit['frame'])==int(match[index]),key)
            check(abs(float(match[method+'_'+key])-float(hit['fraction']))<1.e-5,key)
    for x,y,limit in [('z1','z2',1.e-10),('rx','ry',1.e-8)]:
        check(math.hypot(*(float(a[c])-float(b[c]) for c in (x,y)))<limit,x)
    check(close(float(b['y'])-float(a['y']),match['restart_distance']),'projection')
    return points


def paired_reference(ref,out):
    """Compare fixed initial noise, not just matching draw labels."""
    base = [r for r in rows(ref/'origin_generation.csv') if r['model']=='v7']
    base += [dict(r,system='lorenz') for r in rows(ref/'cross_flow_samples.csv') if r['arm']=='v7']
    draws = {(r['system'],r['draw'],r['mode']):r for r in base if r['mode'] in ('soft','hard')}
    check(len(draws)==(len(SHAPES)+1)*len(PAIRS),'v7 generation')
    for row in out['samples']:
        original = draws[row['name'],row['draw'],row['mode']]
        shared([row,original],('n','steps','initial'),row['name'])
    old = [r for r in rows(ref/'cross_flow_tracks.csv') if r['arm']=='v7']
    check(len(old)==10,'v7 Lorenz')
    shared(old+out['flow']+out['clean_flow'],('tracks',),'Lorenz observations')


def collect(src,dest,ref=HERE/'results'):
    out = defaultdict(list)
    reference = {(r['name'],r['seed'],r['draw'],r['mode']):r for r in rows(ref/'ability_samples.csv')
                 if r['root']=='abilityFit' and r['arm']=='set'}
    for seed in SEEDS:
        opt = training(src,'lorenz',seed,FLOW+PARTS)
        out['training'].extend(opt)
        out['flow'].extend(trajectory(src,seed,ref,opt))
        for arm in ('start',*FLOW,*PARTS):
            if arm!='start':
                out['samples'].extend(sample(src,'lorenz',seed,arm,False,reference))
            out['samples'].extend(sample(src,'lorenz',seed,arm,True,reference))
    for name in SHAPES:
        for seed in (*SEEDS,29):
            arms = (*MAIN,'difference') if seed==29 else (*MAIN,'anchored','difference')
            out['training'].extend(training(src,name,seed,arms))
            analytic(src,name,seed,arms,out)
            if seed!=29:
                for arm in arms:
                    out['samples'].extend(sample(src,name,seed,arm,False,reference))
                out['samples'].extend(sample(src,name,seed,'difference',True,reference))
    for seed in SEEDS:
        clean(src,seed,out)
    paired_reference(ref,out)
    ks(src,out)
    contacts(src,out)
    out['witness'] = witness(src,out['contacts'])
    dest.mkdir(exist_ok=True,parents=True)
    for k,batch in out.items():
        table(dest/f'join_{k}.csv',batch)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    args = p.parse_args()
    collect(args.source,args.dest)
