"""Check analytic and KS controls against the fixed Difference experiment."""
from collections import defaultdict

from join_report import PAIRS,SEEDS,SHAPES,check,close,exactly,handoffs,shared,take
from sector_report import FIXED,subset

ARMS = ('double','local','plane')
DRAW_ARMS = ('local','plane')
AIM = ('aim','coupled')


def readout(r,key):
    check(all(0<=float(r[k])<1.e-5 for k in ('soft_delta','hard_delta')),key)


def samples(batch,reference,column,key):
    fields = ('initial','n','steps','switch')
    if column=='mode':
        fields += ('parameters','start_w1')
    check(len(batch)==len(PAIRS) and {(r['draw'],r[column]) for r in batch}==PAIRS,key)
    for r in batch:
        ref, = subset(reference,draw=r['draw'],**{column:r[column]})
        shared([r,ref],fields,key)
        readout(r,key)
        check(float(r['w1'])>=0,key)
        if r['arm']=='start':
            check(close(r['w1'],ref['w1']),key)


def surface(src,out,old,name,seed,*,tag='chord',arms=ARMS,draws=DRAW_ARMS):
    key = f'{name}_{seed}'
    meta = dict(name=name,seed=seed,data_seed=31 if seed==29 else 1)
    baseline, = subset(old['training'],**meta,arm='difference')
    fits = []
    for arm in arms:
        row, = take(src/f'{tag}Surface'/f'{key}_{arm}_fit.csv',**meta,arm=arm)
        fits.append(row)
    shared([baseline,*fits],FIXED,key)
    out['surface_training'].extend(fits)

    geo = take(src/f'{tag}Mesh'/f'{key}_geometry.csv',**meta)
    exactly(geo,'arm',arms,key)
    base, = subset(old['geometry'],**meta,arm='difference')
    # Gate membership is fixed. Correct reconstruction of its candidates can change.
    shared([base,*geo],('grid','margin','allocated','scan_points','mesh_points','U_overlap_points',
                        'A_pair_opportunities','U_pair_opportunities','seam_edges','seam_third_intervenes',
                        'ordered_pairs','ordered_triples','triple_groups','triple_points'),key)
    for r in geo:
        check(0<=int(r['U_double_ok_points'])<=int(r['U_covered_points'])<=int(r['mesh_points']),key)
        check(int(r['U_double_ok_points'])<=int(r['U_overlap_points']),key)
    out['geometry'].extend(geo)

    domain = take(src/f'{tag}Mesh'/f'{key}_domain.csv',**meta)
    check(len(domain)==4*len(arms),key)
    for grid in (96,192):
        for region in ('band','tie'):
            batch = subset(domain,grid=grid,region=region)
            exactly(batch,'arm',arms,key)
            ref, = subset(old['domain'],**meta,arm='difference',grid=grid,region=region)
            shared([ref,*batch],('checks','third','core','outer'),key)
            for r in batch:
                check(0<=int(r['outside'])<=int(r['checks']),key)
                for part in ('core','outer'):
                    check(0<=int(r[part+'_exit'])<=min(int(r[part]),int(r['outside'])),key)
    out['domain'].extend(domain)
    if seed in SEEDS:
        base = subset(old['samples'],name=name,seed=seed,arm='difference',recalibrated=1)
        for arm in draws:
            batch = take(src/f'{tag}Draw'/f'{key}_{arm}_samples.csv',name=name,seed=seed,
                         arm=arm,recalibrated=1,n=5000,steps=100)
            samples(batch,base,'mode',key)
            out['surface_samples'].extend(batch)


def ks(src,out,old,seed,mode,*,methods=ARMS):
    key = f'ks_{mode}_{seed}'
    meta = dict(seed=seed,mode=mode)
    folder = src/mode/f's{seed}'
    fits = take(folder/'training.csv',**meta,base='difference')
    exactly(fits,'arm',methods,key)
    base, = subset(old['ks_training'],**meta,arm='difference')
    shared([base,*fits],FIXED,key)
    out['ks_training'].extend(fits)

    arms = ['start',*methods]
    if mode=='diffusion':
        arms.extend(a+'_cal' for a in methods)
    flow = take(src/f'{key}_flow.csv',**meta,n_test=1000,frames=1313)
    exactly(flow,'arm',arms,key)
    handoffs(flow,key)
    base, = subset(old['ks_flow'],**meta,arm='start')
    shared([base,*flow],('center','scale','score_scale','tracks','inside','switches','valid','interrupted'),key)
    for r in flow:
        readout(r,key)
        if r['arm']=='start':
            for field in ('soft_nrmse','hard_nrmse','c1_p95','fail','tie_fail'):
                check(close(r[field],base[field]),(key,field))
        else:
            out['ks_flow'].append(r)

    # The denoising adapter vanishes at the clean endpoint. Keep both generated
    # distributions, but require the paired clean errors and seam statistics to agree.
    if mode=='diffusion':
        for arm in methods:
            shared([r for r in flow if r['arm'] in (arm,arm+'_cal')],
                   ('soft_nrmse','hard_nrmse','c1_p95','c1_max','fail','tie_fail'),key)
        draws = take(src/f'{key}_samples.csv',**meta,n=192,steps=100)
        check(len(draws)==len(arms)*len(PAIRS),key)
        reference = subset(old['ks_samples'],**meta,arm='start')
        for arm in arms:
            batch = subset(draws,arm=arm)
            samples(batch,reference,'readout',key)
            if arm!='start':
                out['ks_samples'].extend(batch)

    contacts = take(folder/'contacts.csv',**meta)
    check(len(contacts)==8*(1+len(methods)),key)
    for k in range(8):
        batch = subset(contacts,expert=k)
        exactly(batch,'arm',('start',*methods),key)
        ref, = subset(old['contacts'],**meta,arm='start',expert=k)
        shared([ref,*batch],('tracks','points','segments','pairs'),key)
        for r in batch:
            check(0<=int(r['top'])<=int(r['hermite'])<=int(r['chords'])<=int(r['pairs']),key)
            if r['arm']=='start':
                shared([ref,r],('chords','hermite','top'),key)
    out['ks_contacts'].extend(r for r in contacts if r['arm']!='start')


def controls(src,out,ref,*,tag='chord',arms=ARMS,draws=DRAW_ARMS):
    keys = ('training','geometry','domain','samples','ks_training','ks_flow','ks_samples','contacts')
    old = {k:take(ref/f'join_{k}.csv') for k in keys}
    for name in SHAPES:
        for seed in (*SEEDS,29):
            surface(src,out,old,name,seed,tag=tag,arms=arms,draws=draws)
    for seed in SEEDS:
        for mode in ('diffusion','clean'):
            ks(src/f'{tag}KS',out,old,seed,mode,methods=arms)


def aim_controls(src,out,ref):
    data = defaultdict(list)
    controls(src,data,ref,tag='chordAim',arms=AIM,draws=AIM)
    for key,rows in data.items():
        out['aim_'+key].extend(rows)
