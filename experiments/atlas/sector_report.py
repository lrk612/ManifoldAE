"""Validate paired geometry, held-out contacts and generated samples."""
import argparse
from collections import defaultdict
from pathlib import Path

from join_report import HERE, PAIRS, SEEDS, SHAPES, check, close, exactly, shared, take
from report import table
from sector_train import PAIRS as MINERS, DOMAIN

ALL = (*MINERS,'edges',*DOMAIN)
MATCH = ('signed','bound','edges','plain','rim')
FIXED = ('seed','gate','graph','observations','steps','batch','edges','candidates')


def subset(records,**filters):
    return [r for r in records if all(r[k]==str(v) for k,v in filters.items())]


def train(src,out,ref,name,seed,mode):
    clean = mode=='clean'
    root = src/('sectorClean' if clean else 'sectorPair')
    arms = (MATCH if clean else ALL) if name=='lorenz' else DOMAIN
    baseline = subset(ref['clean_training' if clean else 'training'],seed=seed,arm='joint')
    if not clean:
        baseline = subset(baseline,name=name)
    check(len(baseline)==1,(name,seed))
    opt = []
    for arm in arms:
        meta = dict(seed=seed,name=name,arm=arm,clean=int(clean))
        prefix = f'{name}_{seed}_{arm}'
        r, = take(root/f'{prefix}_train.csv',**meta,data_seed=31 if seed==29 else 1)
        check(r['base']==('joint' if arm in DOMAIN else 'difference'),prefix)
        opt.append(r)
        if arm in DOMAIN:
            continue
        mining = take(root/f'{prefix}_mine.csv')
        check(len(mining)==(1 if arm in ('nearest','frozen') else 6),prefix)
        for i,entry in enumerate(mining):
            check(close(entry['progress'],i/6),prefix)
            out['mining'].append(dict(**meta,**entry))
    shared(baseline+opt,FIXED,name)
    shared([r for r in opt if r['arm'] in DOMAIN],('observed','rim','fallback','bank_id'),name)
    out['training'].extend(opt)


def analytic(src,out,ref,name,seed):
    for kind in ('geometry','domain'):
        source = src/'sectorSurface'/f'{name}_{seed}_{kind}.csv'
        data = take(source,name=name,seed=seed)
        baseline = subset(ref[kind],name=name,seed=seed,arm='joint')
        if kind=='geometry':
            exactly(data,'arm',DOMAIN,source)
            shared(data+baseline,('data_seed','allocated','grid','U_covered_points','U_overlap_points',
                                  'U_pair_opportunities','seam_edges','ordered_pairs','ordered_triples'),name)
        else:
            check(len(data)==4*len(DOMAIN),name)
            for row in baseline:
                g = subset(data,grid=row['grid'],region=row['region'])
                exactly(g,'arm',DOMAIN,source)
                shared([row,*g],('data_seed','checks','third','outer','core'),name)
                check(all(0<=int(r['outside'])<=int(r['checks']) for r in g),source)
        out[kind].extend(data)


def verify_contacts(records,reference,arms):
    check(len(records)==8*len(arms),'contact table size')
    for k in range(8):
        batch = subset(records,expert=k)
        exactly(batch,'arm',arms,k)
        base, = subset(batch,arm='difference')
        old, = subset(reference,expert=k)
        shared([base,old],('chords','hermite','top'),k)
        shared([*batch,old],('tracks','points','segments','pairs'),k)
        for r in batch:
            for prefix,num in (('','hermite'),('top_','top')):
                a,b,c = [int(r[prefix+x]) for x in ('kept','lost','new')]
                check(a+b==int(base[num]) and a+c==int(r[num]),k)
                check(0<=int(r[prefix+'over10'])<=int(r[prefix+'over05'])<=int(r[num]),k)
                check(0<=int(r[prefix+'recovered'])<=b,k)
            check(int(r['top'])<=int(r['hermite'])<=int(r['chords'])<=int(r['pairs']),k)
            if int(base['top']):
                check(r['source_first']==base['top_first'] and r['source_second']==base['top_second'],k)
            for pre in ('','source_'):
                if int(r[pre+'confirmed']):
                    check(all(r[pre+t+'_'+f]=='1' for t in ('dense','restart') for f in ('valid','both_top')),k)
                    check(float(r[pre+'restart_distance'])>1.e-5,k)


def lorenz(src,out,ref,seed,mode):
    clean = mode=='clean'
    arms = ('difference',*(MATCH if clean else ALL))
    flow = take(src/('sectorCheck' if clean else 'sectorFlow')/f'lorenz_{seed}_flow.csv',seed=seed)
    previous = subset(ref['clean_flow' if clean else 'flow'],seed=seed,arm='difference')
    if not clean:
        flow = previous+flow
    exactly(flow,'arm',arms,mode)
    shared(flow+previous,('tracks','switches','inside','valid','interrupted'),seed)
    shared(previous+subset(flow,arm='difference'),('fail','tie_fail','hard','soft','c1_p95'),mode)
    for r in flow:
        check(int(r['switches'])==int(r['valid'])+int(r['interrupted']),mode)
        check(int(r['failed_owner'])<=int(r['fail'])<=int(r['switches']),mode)
    data = take(src/('sectorCheck' if clean else 'sectorContacts')/f'lorenz_{seed}_contacts.csv',seed=seed)
    old = subset(ref['contacts'],mode='lorenz_clean' if clean else 'lorenz',seed=seed,arm='difference')
    verify_contacts(data,old,arms)
    audit = take(src/('sectorCleanAudit' if clean else 'sectorAudit')/f'lorenz_{seed}_audit.csv',
                 seed=seed,clean=int(clean))
    check(len(audit)==16*len(arms),seed)
    for part in ('train','test'):
        for k in range(8):
            rows = subset(audit,part=part,expert=k)
            exactly(rows,'arm',arms,k)
            shared(rows,('points','pairs','far','observations'),k)
            if part=='test':
                shared(rows+subset(data,expert=k),('points',),k)
            for r in rows:
                check(int(r['flip_far'])<=int(r['flip'])<=int(r['below'])<=int(r['pairs']),k)
                check(int(r['flip'])<=int(r['rho_bad']),k)
    out['audit'].extend(audit)
    out['contacts'].extend(dict(mode=mode,**r) for r in data)
    # The reference for rescued / damaged is Start in the diffusion arm.
    out['flow'].extend(dict(mode=mode,compared_to='difference' if clean else 'start',**r) for r in flow)


def samples(src,out,ref,name,seed):
    arms = (*MATCH,'hinge') if name=='lorenz' else ('plain','rim')
    reference = subset(ref['samples'],seed=seed,name=name,arm='difference',recalibrated=1)
    for arm in arms:
        for calibrated,tag in enumerate(('sectorDraw','sectorCal')):
            path = src/tag/f'{name}_{seed}_{arm}_samples.csv'
            data = take(path,name=name,seed=seed,arm=arm,recalibrated=calibrated)
            check(len(data)==6 and {(r['draw'],r['mode']) for r in data}==PAIRS,path)
            for r in data:
                row, = subset(reference,draw=r['draw'],mode=r['mode'])
                shared([r,row],('n','steps','initial','start_w1','parameters','switch'),path)
                check(max(float(r[k]) for k in ('soft_delta','hard_delta'))<1.e-5,path)
            out['samples'].extend(data)

def rescue(src,out,seed,mode):
    clean = mode=='clean'
    file = src/('sectorMatch' if clean else 'sectorRescue')/f'lorenz_{seed}_rescue.csv'
    data = take(file,seed=seed,clean=int(clean))
    for arm in ('difference',*MATCH):
        expected = subset(out['contacts'],seed=seed,mode=mode,arm=arm)
        cases = [r for r in expected if int(r['top'])]
        for group in ('all','forced'):
            matches = subset(data,source=arm,group=group)
            for r in cases:
                block = subset(matches,expert=r['expert'])
                exactly(block,'arm',('difference',*MATCH) if arm=='difference' else (arm,),file)
                shared(block,('top','dense','n','max_dist'),file)
                shared(block+[r],('top',),file)
            check(len(matches)==len(cases)*(len(MATCH)+1 if arm=='difference' else 1),file)
    for r in data:
        n = int(r['n'])
        check(n<=int(r['dense'])<=int(r['top']),file)
        check(int(r['missing'])+int(r['both'])==n,file)
        check(int(r['only_same'])+int(r['distinct'])==int(r['both']),file)
        check(int(r['band'])<=int(r['distinct']),file)
        if r['group']=='forced' and r['source']==r['arm']:
            check(int(r['own'])==0,file)
    out['rescue'].extend(data)


def ks(src,out,ref,seed,mode):
    path = src/'sectorKS'
    folder = path/mode/f's{seed}'
    train = take(folder/'training.csv',seed=seed,mode=mode)
    exactly(train,'arm',MATCH,folder)
    shared(train+subset(ref['ks_training'],seed=seed,mode=mode),FIXED,folder)
    out['ks_training'].extend(train)
    config = f'ks_{mode}_{seed}'
    arms = ['start',*MATCH]
    measured = take(path/f'{config}_flow.csv',seed=seed,mode=mode,n_test=1000,frames=1313)
    if mode=='diffusion':
        arms.extend(['rim_cal','signed_cal'])
        draws = take(path/f'{config}_samples.csv',mode=mode,seed=seed,n=192,steps=100)
        check(len(draws)==6*len(arms),config)
        for arm in arms:
            batch = subset(draws,arm=arm)
            check({(r['draw'],r['readout']) for r in batch}==PAIRS,arm)
            for r in batch:
                old, = subset(ref['ks_samples'],seed=seed,mode=mode,arm='start',draw=r['draw'],readout=r['readout'])
                shared([old,r],('initial','switch'),arm)
                if arm=='start':
                    check(close(r['w1'],old['w1']),arm)
        for a in ('signed','rim'):
            shared([r for r in measured if r['arm'] in (a,a+'_cal')],
                   ('soft_nrmse','hard_nrmse','c1_p95','fail','tie_fail'),a)
        out['ks_samples'].extend(draws)
    exactly(measured,'arm',arms,config)
    baseline = subset(ref['ks_flow'],seed=seed,mode=mode,arm='start')
    shared(baseline+measured,('center','scale','tracks','switches','inside','valid','interrupted'),config)
    for r in measured:
        check(max(float(r[k]) for k in ('soft_delta','hard_delta'))<1.e-5,config)
    for k in ('soft_nrmse','hard_nrmse','c1_p95'):
        check(close(baseline[0][k],subset(measured,arm='start')[0][k]),config)
    contacts = take(folder/'contacts.csv',seed=seed,mode=mode)
    check(len(contacts)==8*(1+len(MATCH)),config)
    for k in range(8):
        g = subset(contacts,expert=k)
        exactly(g,'arm',('start',*MATCH),k)
        shared(g+subset(ref['contacts'],arm='start',seed=seed,mode=mode,expert=k),
               ('tracks','points','segments','pairs'),k)
    out['ks_flow'].extend(measured)
    out['ks_contacts'].extend(contacts)


def branch(src,out,ref,seed):
    arms = ('continue','spatial','residual')
    root = src/'sectorSplit'
    fits,select,draws = [],[],[]
    for arm in arms:
        prefix = f'lorenz_{seed}_{arm}'
        fit, = take(root/f'{prefix}_split_train.csv',seed=seed,arm=arm,steps=3000)
        fits.append(fit)
        choice = take(root/f'{prefix}_select.csv',seed=seed,arm=arm)
        exactly(choice,'expert',map(str,range(8)),prefix)
        chosen = [int(r['expert']) for r in choice if int(r['conflicts'])>0]
        check(int(fit['k'])==(8 if arm=='continue' else 8+len(chosen)),prefix)
        select.extend(choice)
        for cal,tag in enumerate(('sectorGen','sectorFresh')):
            data = take(src/tag/f'{prefix}_samples.csv',seed=seed,arm=arm,recalibrated=cal)
            check(len(data)==6 and {(r['draw'],r['mode']) for r in data}==PAIRS,prefix)
            for r in data:
                old, = subset(ref['samples'],seed=seed,arm='difference',name='lorenz',
                              recalibrated=1,mode=r['mode'],draw=r['draw'])
                shared([r,old],('initial','n','steps','switch','start_w1'),prefix)
                check(max(float(r[k]) for k in ('soft_delta','hard_delta'))<1.e-5,prefix)
            draws.extend(data)
    for k in range(8):
        batch = subset(select,expert=k)
        shared(batch,('points','conflicts'),seed)
        audit, = subset(out['audit'],seed=seed,expert=k,part='train',clean=0,arm='difference')
        check(batch[0]['conflicts']==audit['flip_far'],(seed,k))
    shared(fits[1:],('parameters','splits','k'),seed)
    shared([r for r in draws if r['arm']!='continue'],('parameters',),seed)
    folder = src/'sectorVerified/diffusion/test0'
    stats = take(folder/f'lorenz_{seed}_split.csv',seed=seed,frames=20000)
    charts = take(folder/f'lorenz_{seed}_charts.csv',seed=seed)
    exactly(stats,'arm',('difference',*arms),seed)
    shared(stats,('tracks','original','forced_original','parent_switches'),seed)
    control, = subset(stats,arm='difference')
    orig, = subset(ref['flow'],seed=seed,arm='difference')
    shared([control,orig],('tracks','fail','tie_fail','hard','soft','switches','c1_p95'),seed)
    roots = subset(out['rescue'],seed=seed,clean=0,arm='difference',source='difference',group='forced')
    for key,field in [('top','top'),('original','dense'),('forced_original','n')]:
        check(sum(int(r[field]) for r in roots)==int(control[key]),(seed,key))
    for r in stats:
        batch = subset(charts,arm=r['arm'])
        n = int(r['k'])
        exactly(batch,'expert',map(str,range(n)),seed)
        parents = list(range(8))+(chosen if r['arm'] in arms[1:] else [])
        check([int(t['parent']) for t in batch]==parents,seed)
        check(int(r['switches'])==int(r['child_switches'])+int(r['parent_switches']),seed)
        check(int(r['fail'])==int(r['child_fail'])+int(r['parent_fail']),seed)
        check(int(r['parent_switches'])==int(control['switches']) and float(r['parent_delta'])<=1.e-10,seed)
        check(int(r['points'])==sum(int(t['points']) for t in batch),seed)
        check(sum(int(t['owners']) for t in batch)==int(r['frames']),seed)
        for p in ('','forced_'):
            check(0<=int(r[p+'isolated'])<=int(r[p+'rescued'])<=int(r[p+'original']),seed)
    out['split_training'].extend(fits)
    out['selection'].extend(select)
    out['split'].extend(stats)
    out['charts'].extend(charts)
    out['split_samples'].extend(draws)


def transfer(src,out,ref):
    # The 3 trained networks are held fixed on each batch of ten new trajectories.
    arms = ('difference','continue','spatial','residual')
    clean_training = []
    for seed in SEEDS:
        opts = []
        for arm in arms[1:]:
            tag = src/'sectorPlain'/f'lorenz_{seed}_{arm}'
            r, = take(tag.with_name(tag.name+'_split_train.csv'),arm=arm,seed=seed,steps=3000)
            opts.append(r)
            choices = take(tag.with_name(tag.name+'_select.csv'),arm=arm,seed=seed)
            exactly(choices,'expert',map(str,range(8)),tag)
            for q in choices:
                row, = subset(out['audit'],arm='difference',seed=seed,clean=1,part='train',expert=q['expert'])
                check(row['flip_far']==q['conflicts'],q)
            if arm=='residual':
                out['clean_selection'].extend(choices)
        shared(opts[1:],('parameters','k','splits'),seed)
        clean_training.extend(opts)
    out['clean_split_training'] = clean_training
    digests = {}
    for mode in ('clean','diffusion'):
        for init in (0,451171,451172,451173):
            for seed in SEEDS:
                label = dict(mode=mode,test_seed=init)
                if mode=='diffusion' and init==0:
                    stats = subset(out['split'],seed=seed)
                    charts = subset(out['charts'],seed=seed)
                else:
                    folder = src/'sectorVerified'/mode/f'test{init}'
                    stats = take(folder/f'lorenz_{seed}_split.csv',seed=seed,frames=20000)
                    charts = take(folder/f'lorenz_{seed}_charts.csv',seed=seed)
                    out['transfer'].extend(dict(**label,**r) for r in stats)
                    out['transfer_charts'].extend(dict(**label,**r) for r in charts)
                exactly(stats,'arm',arms,label)
                shared(stats,('tracks','parent_switches','original','forced_original'),label)
                base, = subset(stats,arm='difference')
                check(digests.setdefault(init,base['tracks'])==base['tracks'],label)
                if not init:
                    old, = subset(ref['clean_flow' if mode=='clean' else 'flow'],seed=seed,arm='difference')
                    shared([old,base],('tracks','switches','fail','tie_fail','soft','hard'),seed)
                for r in stats:
                    batch = subset(charts,arm=r['arm'])
                    exactly(batch,'expert',map(str,range(int(r['k']))),label)
                    check(int(r['parent_switches'])==int(base['switches']),label)
                    check(float(r['parent_delta'])<=1.e-10,label)
                    check(int(r['parent_fail'])+int(r['child_fail'])==int(r['fail']),label)
                    check(int(r['parent_switches'])+int(r['child_switches'])==int(r['switches']),label)
                    check(sum(int(t['owners']) for t in batch)==20000,label)
                    check(int(r['top_kept'])+int(r['top_new'])==int(r['top']),label)
                    check(int(r['top_kept'])+int(r['top_lost'])==int(base['top']),label)
                    for p in ('','top_'):
                        extra = int(r[p+'recovered_over10'])
                        check(0<=extra<=int(r[p+'recovered'])<=int(r[p+'lost']),label)
                        check((extra>0)==(float(r[p+'recovered_max'])>.10),label)
                    check(int(r['forced_isolated'])<=int(r['forced_rescued'])<=int(r['forced_original']),label)
                    if r['arm']!='difference':
                        t, = subset(clean_training if mode=='clean' else out['split_training'],
                                    seed=seed,arm=r['arm'])
                        check(t['k']==r['k'],label)
    check(len(set(digests.values()))==4,'Independent batches')


def examples(src,out):
    data = take(src/'sectorExample'/'examples.csv')
    check(len(data)==816,'Examples')
    for case,arm in [('baseline','difference'),('remaining','residual')]:
        for side in (0,1):
            group = subset(data,case=case,side=side)
            shared(group,('index','seed'),case)
            for method in ('difference','residual'):
                exactly(subset(group,arm=method),'step',map(str,range(102)),case)
        a,b = subset(data,case=case,arm=arm,step=0)
        check(a['expert']==b['expert'] and float(b['y'])-float(a['y'])>.1,case)
        for key in ('z1','z2','rx','ry'):
            check(abs(float(a[key])-float(b[key]))<1.e-9,case)
    out['examples'] = data


def collect(src,dest,base=HERE/'results'):
    out = defaultdict(list)
    ref = {f.stem[5:]:take(f) for f in base.glob('join_*.csv')}
    for seed in SEEDS:
        for mode in ('diffusion','clean'):
            train(src,out,ref,'lorenz',seed,mode)
            lorenz(src,out,ref,seed,mode)
            rescue(src,out,seed,mode)
            ks(src,out,ref,seed,mode)
        samples(src,out,ref,'lorenz',seed)
        branch(src,out,ref,seed)
        dual = take(src/'sectorCross'/f'lorenz_{seed}_cross.csv',seed=seed)
        for mode in ('diffusion','clean'):
            cases = subset(out['rescue'],clean=int(mode=='clean'),seed=seed,
                           source='difference',arm='difference',group='forced')
            for metric in ('distinct','band','missing','both_top','different','delivered'):
                g = subset(dual,source=mode,metric=metric)
                check(sum(int(r['n']) for r in g)==sum(int(r['n']) for r in cases),mode)
                for r in g:
                    check(int(r['n'])==int(r['diffusion'])+int(r['clean'])
                          -int(r['both'])+int(r['neither']),metric)
                    if metric in ('both_top','different','delivered'):
                        check(int(r[mode])==0,metric)
                    else:
                        old, = subset(cases,expert=r['expert'])
                        check(r[mode]==old[metric],metric)
        out['cross'].extend(dual)
    screen = take(src/'sectorSplit'/'screen.csv')
    for name in (*SHAPES,'ks'):
        for seed in (SEEDS if name=='ks' else (*SEEDS,29)):
            exactly(subset(screen,name=name,seed=seed),'expert',map(str,range(4 if name=='circle' else 8)),name)
    out['screen'].extend(screen)
    transfer(src,out,ref)
    examples(src,out)
    for name in SHAPES:
        for seed in (*SEEDS,29):
            train(src,out,ref,name,seed,'diffusion')
            analytic(src,out,ref,name,seed)
            if seed in SEEDS:
                samples(src,out,ref,name,seed)
    dest.mkdir(parents=True,exist_ok=True)
    for key,batch in out.items():
        table(dest/f'sector_{key}.csv',batch)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    args = p.parse_args()
    collect(args.source,args.dest)
