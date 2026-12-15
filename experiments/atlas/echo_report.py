"""Paired risk, seam, generation and orientation results. Check identities before publishing."""
from collections import defaultdict
from itertools import product
from math import isclose,isfinite

import echo_pair
from basin_report import CASES,SEEDS,MODES,pair,check,check_flow,check_samples
from echo_probe import slug
from report import HERE,rows,table


def same(a,b,keys,tol=1.e-7):
    return all(isclose(float(a[k]),float(b[k]),abs_tol=1.e-11,rel_tol=tol) for k in keys)


def collect_geometry(root,net,rec,add,match=None):
    mesh = rows(root/'charts.csv')
    edges = rows(root/'domains.csv')
    check([v['grid']+v['region'] for v in edges]==['96band','96tie','192band','192tie'],root)
    for label,grid,tie in [('coarse',96,edges[1]),('geometry',192,edges[3])]:
        r, = rows(root/(label+'.csv'))
        check(int(r['grid'])==grid and r['allocated']==net['k'] and
              int(r['seam_edges'])*2==int(tie['checks']) and
              int(r['U_double_ok_points'])<=int(r['U_overlap_points'])<=int(r['mesh_points']) and
              int(r['U_covered_points'])<=int(r['mesh_points']) and same(r,rec,['hard','soft']),root)
        if match:
            check(same(r,match[label],['A_pair_opportunities','U_pair_opportunities',
                                       'U_overlap_points','seam_edges'],0.),root)
        if grid==192:
            for domain in ('A','U'):
                g = [v for v in mesh if v['domain']==domain]
                for f in ('vertices','components','flips','overlap_pairs'):
                    check(sum(int(v[f]) for v in g)==int(r[domain+'_'+f]),(root,f))
        add(label,[r])
    add('mesh',mesh)
    add('domains',edges)


def collect_metric(root,out,cache,subset=None):
    branches = [r for r in out['probe'] if r['part']!='train' and r['arm']=='metric'
                and r['base']==('refined' if r['name']=='lorenz' else 'stress')]
    check(len(branches)==48,'Incomplete paired gates')
    ref = defaultdict(list)
    for r in echo_pair.archive('basin_samples'):
        if r['arm']==('refined' if r['name']=='lorenz' else 'stress'):
            ref[r['name'],r['data_seed'],r['seed']].append(r)
    old = {r['point']:r for r in echo_pair.archive('basin_replay')
           if r['arm']=='refined' and r['phase']=='diffusion'}
    for row in branches:
        n,d,s,m,b = [row[f] for f in ('name','data_seed','seed','mode','base')]
        stem = slug(n,d,s,m,b)
        key = (n,d,s)
        meta = dict(name=n,data_seed=d,seed=s,phase=m,base=b,trial=row['trial'])
        def add(tag,batch):
            out[tag].extend({**v,**meta} for v in batch)
        for tag in (['echoFlow'] if n=='lorenz' else ['echoShape'])+(
                ['echoDraw','echoTime'] if m=='diffusion' else []):
            if subset is not None and (tag,stem) not in subset:
                continue
            path = root/tag/stem
            if tag!='echoTime':
                net, = rows(path/'branch.csv')
                check(all(net[k]==row[k] for k in ('name','data_seed','seed','mode','base','trial',
                                                   'weight','scale','radius','k'))
                      and net['arm']=='metric' and net['learned']=='4096',path)
                pair(cache,('network',stem),(net['parameters'],net['observations']))
                add('branches',[dict(net,stage=tag)])
            if tag in ('echoDraw','echoTime'):
                arm = 'metric' if tag=='echoDraw' else 'tempered'
                # The generic sampling helper defaults to lorenz. Use the
                # verified dataset identity of this branch for all six rows.
                batch = rows(path/'samples.csv')
                check_samples(ref[key],cache,key)
                check_samples(batch,cache,key)
                check(all(v['arm']==arm and v['parameters']==ref[key][0]['parameters']
                          and v['data_seed']==d and v['seed']==s and 0<float(v['switch'])<.99
                          and v['recalibrated']=='1' for v in batch),path)
                if tag=='echoTime':
                    check(all(v['name']==n and v['weight']==row['weight'] and v['learned']=='4096'
                              and v['trial']==row['trial'] and v['base']==b for v in batch),path)
                else:
                    check(max(float(net[f]) for f in ('end_delta','mid_delta'))<1.e-4,path)
                add('samples',[dict(v,weight=row['weight'],learned=4096) for v in batch])
                continue
            rec = rows(path/'reconstruction.csv')
            check([r['policy'] for r in rec]==['raw','timed'] and rec[0]['hard']==rec[1]['hard']
                  and rec[0]['observations']==rec[1]['observations'],path)
            add('reconstruction',rec)
            if n=='lorenz':
                get = lambda part:rows(path/f'lorenz_{s}_{part}.csv')
                split, = get('split')
                charts,seams = get('charts'),get('seams')
                a = check_flow(split,charts,seams,rec,path)
                check(a['tracks']==row['observations']==rec[1]['observations'] and
                      same(row,rec[1],['soft','hard']) and int(a['failed'])==int(row['after_bad'])
                      and all(a[f]==row['after_'+f] for f in ('switches','fail','inside','points',
                              'covered','overlap','double_ok')),path)
                check(int(a['outside'])==int(row['after_band_off_main']) and
                      sum(int(r['components']) for r in charts)==int(row['after_band_components']),path)
                copies = rows(path/'replay.csv')
                for f in copies:
                    r = old[f['point']]
                    check(all(f[v]==r[v] for v in ('data_seed','seed','replay_point','test_seed'))
                          and f['mode']==m and f['arm']=='metric',path)
                for k,v in [('flow',[a]),('charts',charts),('seams',seams),('replay',copies)]:
                    add(k,v)
            else:
                check(rec[0]['n']=='65536',path)
                collect_geometry(path,net,rec[0],add)
                if n in ('torus','klein','mobius'):
                    folds = rows(path/'fold.csv')
                    check(len(folds)==int(net['k']),path)
                    for v in folds:
                        if int(v['collision']):
                            check(float(v['x_distance'])>1.e-5 and float(v['z_distance'])<1.e-10
                                  and min(float(v['margin0']),float(v['margin1']))>-.5,path)
                    add('fold',folds)
    if subset is None:
        for m in MODES:
            ids = [v['point'] for v in out['replay'] if v['phase']==m]
            check(len(ids)==len(set(ids))==32,'Incomplete fixed pairs')
        check(len(out['flow'])==18 and len(out['geometry'])==30 and len(out['samples'])==288,
              'Incomplete metric comparison')


def collect_heads(root,out,cache,skip_flow=False):
    """Only the final affine coordinate layer can change. Preserve unchanged controls."""
    from echo_rank_report import KEYS
    ref = defaultdict(list)
    for tag in ('reconstruction','geometry','coarse','normal','domains','flow','samples'):
        for r in echo_pair.archive('basin_'+tag):
            ref[(tag,r['arm'],*(r[k] for k in KEYS))].append(r)
    variants = {}
    for r in out['head_training']:
        if r['expert']=='0':
            variants.setdefault((r['stem'],'source'),r)
            variants[r['stem'],r['arm']] = r
    check(len(variants)==155,'Incomplete orientation arms')
    for (stem,arm),info in variants.items():
        n,d,s,m,t = key = tuple(info[k] for k in KEYS)
        if skip_flow and n=='lorenz':
            continue
        cohort = info['cohort']
        base = 'local' if cohort=='witness' else 'stress'
        changed = arm!='source' and int(info['changed'])>0
        tag = 'echoThird' if n=='lorenz' else ('echoSecond' if arm in ('dense','buffer') else 'echoFirst')
        path = root/(tag+'Eval')/stem
        meta = dict(zip(KEYS,key),cohort=cohort,arm=arm,stem=stem,changed=int(changed))

        def add(part,records):
            out['head_'+part].extend({**v,**meta} for v in records)

        def prior(part):
            return ref[(part,base,*key)]

        old = prior('reconstruction')
        rec = old
        if changed:
            rec = rows(path/(arm+'_reconstruction.csv' if n=='lorenz' else arm+'/reconstruction.csv'))
        check(len(rec)==len(old)==2 and rec[0]['hard']==rec[1]['hard'] and
              all(a[k]==b[k] for a,b in zip(old,rec) for k in ('policy','n','observations')),meta)
        add('reconstruction',rec)
        if n=='lorenz':
            before, = prior('flow')
            if changed:
                get = lambda part:rows(path/f'lorenz_{s}_{part}.csv')
                summary = {r['arm']:r for r in get('split')}
                u,v = summary['source'],summary[arm]
                check(all(u[f]==v[f]==before[f] for f in
                          ('tracks','switches','inside','overlap','valid','points','k')) and
                      all(u[f]==before[f] for f in ('top','top_over10','fail','hard','tie_fail')) and
                      rec[0]['logits']==old[0]['logits'],meta)
                cc = [r for r in get('charts') if r['arm']==arm]
                ss = [r for r in get('seams') if r['arm']==arm and r['group']=='all']
                current = check_flow(v,cc,ss,rec,stem)
                check(int(v['fail'])==int(u['fail'])-int(v['parent_rescued'])+
                      int(v['parent_damaged']),meta)
                add('charts',cc)
                add('seams',ss)
            else:
                current = dict(before,parent_rescued=0,parent_damaged=0)
            add('flow',[current])
        else:
            match = {k:prior(k)[0] for k in ('geometry','coarse')}
            if changed:
                collect_geometry(path/arm,info,rec[0],add,match)
                domains = rows(path/arm/'domains.csv')
                check(len(prior('domains'))==4 and all(a[f]==b[f] for a,b in
                      zip(domains,prior('domains')) for f in ('grid','region','checks','third')),meta)
                normal, = rows(path/arm/'normal.csv')
                check(all(normal[k]==prior('normal')[0][k] for k in
                      ('owners','directions','observations','projection','h_t_gain','h_w_ratio','h_n_ratio')),meta)
                add('normal',[normal])
            else:
                for part in ('geometry','coarse','normal','domains'):
                    add(part,prior(part))
        if m=='diffusion':
            samples = prior('samples')
            check_samples(samples,cache,key[:3])
            if changed:
                new = rows(root/(tag+'Gen')/stem/(arm+'_samples.csv'))
                check_samples(new,cache,key[:3])
                check(all(v['arm']==arm and v['parameters']==samples[0]['parameters']
                          and v['name']==n and v['data_seed']==d and v['seed']==s and
                          v['recalibrated']=='1' for v in new),meta)
                samples = new
            add('samples',samples)


def collect_series(root,out):
    from echo_series import GROUP,ARMS,DRAWS,SAMPLES
    from statistics import mean
    for name,group in GROUP.items():
        path = root/'echoSeries'/name
        rec,samples = [rows(path/(part+'.csv')) for part in ('scores','samples')]
        a = rec[0]
        keys = list(a)[:list(a).index('arm')]
        check(a['group']==group and a['name']==name and a['fit']=='5000' and a['seed']=='1'
              and len(a['inputs'])==len(a['weight'])==len(a['model'])==len(a['base'])==64
              and float(a['delta'])<1.e-8 and int(a['k'])==2*int(a['d'])
              and 0<float(a['clock'])<.99 and int(a['learned'])==int(a['width'])*64,path)
        check(all(v[f]==a[f] for v in rec+samples for f in keys),path)
        modes = ('soft','hard')
        check(sorted((v['arm'],v['mode']) for v in rec)==sorted(product(ARMS,modes)),path)
        check(sorted((v['arm'],v['mode'],int(v['draw'])) for v in samples)==
              sorted(product(ARMS,modes,DRAWS)),path)
        cache = {}
        for r in samples:
            pair(cache,('noise',r['draw']),r['noise'])
            pair(cache,'target',r['target'])
            check(int(r['n'])==SAMPLES and r['steps']=='100' and 0<float(r['w1'])<float('inf'),path)
        check(len({r['noise'] for r in samples})==len(DRAWS),path)
        for r in rec:
            arm,mode = r['arm'],r['mode']
            check(r['n']==a['n_test'] and int(r['better'])+int(r['worse'])<=int(r['changed'])<=int(r['n'])
                  and (arm!='prior' or int(r['changed'])==0)
                  and 0<float(r['full'])<float('inf') and 0<float(r['end'])<float('inf')
                  and r['oracle_hard']==a['oracle_hard'] and
                  (mode!='hard' or float(r['oracle_hard'])<=float(r['full'])+1.e-6),path)
            pair(cache,arm,tuple(r[f] for f in ('changed','better','worse')))
            if group=='single':
                check(r['full']==r['end'],path)
            w = [float(v['w1']) for v in samples if v['mode']==mode and v['arm']==arm]
            out['series'].append(dict(r,w1=mean(w),minimum=min(w),maximum=max(w)))
        out['series_draws'].extend(samples)


def compare(out):
    """Compare each system to an independently decoded v7 on paired initial noise."""
    from statistics import mean
    arch = echo_pair.archive
    def select(g,**opts):
        return [r for r in g if all(r[k]==str(v) for k,v in opts.items())]
    ref_rec = arch('origin_v7')
    ref_draw = select(arch('origin_generation'),stage='reference',model='v7',seed=1)
    prior = select(arch('basin_reconstruction'),phase='diffusion',policy='timed')
    draws = arch('basin_samples')
    numeric = select(arch('shared_surface_mesh'),study='FF',tag='trimmed')
    for n in ('circle','sphere','mobius','torus','klein','lorenz'):
        flow = n=='lorenz'
        arm = 'refined' if flow else 'stress'
        trimmed = (select(arch('shared_surface_scores'),case='l8',study='FA',tag='trimmed') if flow
                   else select(numeric,name=n))
        step = (select(arch('step_scores'),case='l8',tag='step') if flow else
                select(arch('step_mesh'),name=n,tag='step'))
        proj = select(arch('implicit_sample'),study='AF',split='test',name=n)
        base = (select(arch('island_reference'),arm='v7',test_seed=451178) if flow
                else select(ref_rec,name=n))
        old = select(prior,name=n,arm=arm)
        new = select(out['reconstruction'],name=n,phase='diffusion',policy='timed')
        joint = select(out['merge_reconstruction'],name=n,phase='diffusion',policy='timed',cohort='paired')
        check(len(old)==len(new)==len(base)*3==(9 if flow else 3),n)
        index = lambda g:sorted((r['data_seed'],r['seed'],r['observations']) for r in g)
        check(index(old)==index(new)==index(joint) and (not flow or
              {r['tracks'] for r in base}=={r['observations'] for r in new}),n)
        for mode in ('soft','hard'):
            v7 = (select(arch('chord_transfer_v7'),arm='v7',mode=mode) if flow else
                  select(ref_draw,system=n,mode=mode))
            v = mean(float(r[mode]) for r in base)
            w = mean(float(r['w1']) for r in v7)
            for choice,batch,g in [
                    ('prior',old,select(draws,name=n,arm=arm,mode=mode)),
                    ('metric',new,select(out['samples'],name=n,arm='metric',mode=mode)),
                    ('tempered',new,select(out['samples'],name=n,arm='tempered',mode=mode)),
                    ('joint',joint,select(out['merge_samples'],name=n,cohort='paired',mode=mode))]:
                def noise(rows):
                    return sorted((r.get('data_seed','1'),r['draw'],r['initial'],r['n'],r['steps']) for r in rows)
                check(len(g)==len(batch)*3 and sorted(noise(v7)*3)==noise(g),n)
                score = lambda records,f:mean(float(r[f]) for r in records)
                nr,wd = score(batch,mode),score(g,'w1')
                drops = (100*(1-nr/v),100*(1-wd/w))
                seed_rec = [score(select(batch,seed=s),mode) for s in SEEDS]
                seed_draw = [score(select(g,seed=s),'w1') for s in SEEDS]
                out['comparison'].append(dict(name=n,mode=mode,arm=choice,models=len(batch),
                    v7_nrmse=v,nrmse=nr,rec_min=min(seed_rec),rec_max=max(seed_rec),
                    v7_w1=w,w1=wd,w1_min=min(seed_draw),w1_max=max(seed_draw),
                    rec_drop=drops[0],w1_drop=drops[1],mean_drop=mean(drops),
                    numeric_nrmse=score(trimmed,mode),step_nrmse=score(step,mode),
                    step_w1=score(step,mode+'_w1'),project_nrmse=score(proj,mode) if proj else '',
                    project_w1=score(proj,mode+'_w1') if proj else ''))


def collect_fields(root,out):
    from statistics import mean
    from origin_report import DRAWS
    arms = ('v7','calibrated','metric')
    for name,frames in [('lo',2000),('cylinder',100),('ks',1313),('fhn_stable',1024)]:
        cache = {}
        path = root/'echoField'/name
        rec,samples = [rows(path/(part+'.csv')) for part in ('scores','samples')]
        check([r['arm'] for r in rec]==list(arms) and
              sorted((r['arm'],r['readout'],int(r['draw'])) for r in samples)==
              sorted(product(arms,('soft','hard'),DRAWS)),path)
        for r in samples:
            check(r['name']==name and r['seed']=='1' and 0<float(r['w1'])<float('inf') and
                  r['n']=='192' and int(r['n_truth'])==min(frames,192) and r['steps']=='100',path)
            pair(cache,r['draw'],r['initial'])
            pair(cache,'target',r['target'])
            pair(cache,r['arm'],r['ts'])
        for r in rec:
            pair(cache,r['arm'],r['ts'])
            pair(cache,'sequence',(r['trajectory'],r['factor'],r['d'],r['k']))
            check(r['name']==name and int(r['frames'])==frames and int(r['n_test'])==min(frames,1000)
                  and 0<=int(r['both_ok'] or 0)<=int(r['switches'])<frames and
                  0<float(r['ts'])<.99 and int(r['k'])==2*int(r['d']),path)
            for m in ('soft','hard'):
                check(0<float(r[m+'_nrmse'])<float('inf') and abs(float(r[m+'_delta']))<1.e-4,path)
                w = [float(v['w1']) for v in samples if v['readout']==m and v['arm']==r['arm']]
                r[m+'_w1'] = mean(w)
            out['fields'].append(r)
        check(rec[1]['ts']==rec[2]['ts'],path)
        out['field_draws'].extend(samples)


def collect_basis(root,out):
    """Native targets, same 192 Gaussian draws before the fitted orthogonal projection."""
    from origin_report import DRAWS
    from statistics import mean
    cache = {}
    for base in (r for r in out['fields'] if r['arm']=='v7'):
        name = base['name']
        d = int(base['d'])
        ref = {int(r['draw']):r for r in out['field_draws'] if r['name']==name}
        for s,m in product(SEEDS,MODES):
            folder = root/'echoBasis'/f'{name}_{s}_{m}'
            rec = rows(folder/'scores.csv')
            sizes = [2*d,4*d]
            check([int(r['k']) for r in rec]==sizes,folder)
            draws = []
            if m=='diffusion':
                draws = rows(folder/'samples.csv')
                check(sorted((int(r['k']),int(r['draw']),r['readout']) for r in draws)==
                      sorted(product(sizes,DRAWS,('soft','hard'))),folder)
                for r in draws:
                    old = ref[int(r['draw'])]
                    check(all(r[f]==old[f] for f in ('target','initial','steps','n','n_truth'))
                          and 0<float(r['w1'])<float('inf'),folder)
                    pair(cache,(name,r['draw']),r['noise64'])
                out['basis_draws'].extend(draws)
            for r in rec:
                check((r['name'],int(r['seed']),r['phase'])==(name,s,m) and
                      all(r[f]==base[f] for f in ('frames','n_test','d','trajectory','factor'))
                      and 0<=int(r['unavailable'])<=int(r['failed'])<=int(r['frames'])
                      and 0<=int(r.get('both_ok') or 0)<=int(r['switches'])<int(r['frames'])
                      and int(r['steps'])==100000 and int(r['gate_steps']) in (0,3000),folder)
                pair(cache,(name,s),(r['initial_model'],r['rng']))
                pair(cache,name,(r['projection'],r['observations'],r['nn']))
                for key in ('soft','hard'):
                    check(float(r['projected_floor'])<=float(r[key+'_nrmse'])+2.e-6<float('inf'),folder)
                    if m=='diffusion':
                        check(float(r[key+'_delta'])<1.e-8 and 0<float(r['clock'])<.99,folder)
                        w = [v for v in draws if v['readout']==key and v['k']==r['k']]
                        check(all(v[k]==r[k] for v in w for k in
                              ('seed','name','weight','projection','observations','clock','phase')),folder)
                        r[key+'_w1'] = mean(float(v['w1']) for v in w)
                out['basis'].append(r)
    check(len(out['basis'])==48 and len(out['basis_draws'])==144,'Native field study')


def collect_motion(root,out):
    cache = {}
    parts = []
    for n,d,_ in CASES:
        if n=='lorenz':
            continue
        for s,m in product(SEEDS,MODES):
            row, = [r for r in out['head_training'] if r['name']==n and r['phase']==m
                    and r['cohort']=='paired' and r['seed']==str(s) and r['arm']=='center'
                    and r['expert']=='0']
            batch = rows(root/'echoMotion'/row['stem']/'motion.csv')
            check([r['direction'] for r in batch]==['tangent','native','outside','ambient'],row['stem'])
            for r in batch:
                check(all(row[k]==r[k] for k in ('stem','name','seed','phase','data_seed','trial'))
                      and r['n']=='4096' and r['draw']=='451193' and int(r['changed'])<=4096
                      and float(r['sigma_min'])>1.e-10 and all(0<=float(r[k])<float('inf') for k in
                      ('drift','drift_p95','drift_max','jump','clean_error','noisy_error')),row['stem'])
                pair(cache,(n,r['direction']),tuple(r[k] for k in
                     ('observations','basis','noise','input_rms')))
                pair(cache,row['stem'],(r['owners'],r['sigma_min']))
            parts.extend(batch)
    check(len(parts)==120,'Paired directional perturbations')
    out['motion'] = parts


def joint_scores(out):
    """Report matched-capacity and enlarged field groups separately. No pooling with real series."""
    from statistics import mean
    for name in ('ks','lo','cylinder','fhn_stable'):
        ref, = [r for r in out['fields'] if r['name']==name and r['arm']=='v7']
        d = int(ref['d'])
        for m in ('soft','hard'):
            for a in ('calibrated','metric','2d','4d'):
                if a in ('2d','4d'):
                    rec = [r for r in out['basis'] if r['name']==name and r['phase']=='diffusion'
                           and int(r['k'])==int(a[0])*d]
                    check(len(rec)==3,(name,a))
                else:
                    rec = [r for r in out['fields'] if r['name']==name and r['arm']==a]
                values = dict(name=name,mode=m,models=len(rec),arm=a,k=rec[0]['k'],d=d)
                for label,key in [('nrmse','rec'),('w1','w1')]:
                    v7 = float(ref[m+'_'+label])
                    scores = [float(r[m+'_'+label]) for r in rec]
                    values.update({label:mean(scores),'v7_'+label:v7,key+'_min':min(scores),
                                   key+'_max':max(scores),key+'_drop':100*(1-mean(scores)/v7)})
                values['mean_drop'] = (values['rec_drop']+values['w1_drop'])/2
                out['field_comparison'].append(values)


def pooled(out):
    """Average within systems first. Keep the real-series test separate."""
    from statistics import mean

    def record(group,mode,arm,scores,n):
        check(len(scores)==n and len({r['name'] for r in scores})==n,(group,mode,arm))
        r,w = [[float(t[key]) for t in scores] for key in ('rec_drop','w1_drop')]
        out['pooled'].append(dict(group=group,mode=mode,arm=arm,systems=n,
            rec_drop=mean(r),w1_drop=mean(w),mean_drop=(mean(r)+mean(w))/2,
            rec_improved=sum(x>0 for x in r),w1_improved=sum(x>0 for x in w)))

    for mode in ('soft','hard'):
        six = [r for r in out['comparison'] if r['arm']=='tempered' and r['mode']==mode]
        record('manifolds',mode,'tempered',six,6)
        if 'field_comparison' in out:
            for arm in ('calibrated','metric','2d','4d'):
                fields = [r for r in out['field_comparison'] if r['arm']==arm and r['mode']==mode]
                record('fields',mode,arm,fields,4)
                record('combined',mode,arm,six+fields,10)
        if 'series' in out:
            g = [r for r in out['series'] if r['mode']==mode]
            ref = {r['name']:r for r in g if r['arm']=='prior'}
            for arm in ('cycle','metric'):
                changes = []
                for r in g:
                    if r['arm']==arm:
                        base = ref[r['name']]
                        changes.append(dict(name=r['name'],
                            rec_drop=100*(1.-float(r['full'])/float(base['full'])),
                            w1_drop=100*(1.-float(r['w1'])/float(base['w1']))))
                record('series',mode,arm,changes,11)


def collect(root=HERE/'out',dest=HERE/'results'):
    import echo_controls,echo_stress,echo_rank_report,echo_merge_report,echo_clip,echo_margin
    out = defaultdict(list,echo_pair.collect(root))
    cache = {}
    collect_metric(root,out,cache)
    out.update(echo_controls.collect(root))
    out.update(echo_rank_report.collect(root))
    out['fine'] = echo_stress.collect(root)
    collect_heads(root,out,cache)
    echo_merge_report.collect_merged(root,out,cache)
    out.update(echo_clip.collect(root))
    if (root/'echoMargin').exists():
        echo_margin.collect(root,out)
    collect_motion(root,out)
    compare(out)
    if (root/'echoSeries').exists():
        collect_series(root,out)
    if (root/'echoField').exists():
        collect_fields(root,out)
    if (root/'echoBasis').exists():
        collect_basis(root,out)
        joint_scores(out)
    if (root/'echoLo').exists():
        import echo_lo
        echo_lo.collect(root,out)
    if (root/'echoCoverage').exists():
        import echo_coverage
        echo_coverage.collect(root,out)
    pooled(out)
    dest.mkdir(exist_ok=True,parents=True)
    for part,records in out.items():
        table(dest/f'echo_{part}.csv',records)
    return out


if __name__=='__main__':
    collect()
