"""Validate paired training covers, held-out tests and sampling ledgers."""
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path

from basin_fit import choice,key
from basin_scan import MODES,winners
from origin_report import DRAWS
from report import rows,table

HERE = Path(__file__).resolve().parent
CASES = (('lorenz',1,8),('lorenz',452001,8),('lorenz',452002,8),('circle',1,2),
         ('sphere',1,4),('mobius',1,4),('torus',1,8),('klein',1,8))
SEEDS = (11,17,23)


def check(ok,why):
    if not ok:
        raise ValueError(why)


def pair(cache,index,values):
    check(cache.setdefault(index,values)==values,('Pair mismatch',index))


def audit_pool(folder,name,d,s,k):
    pool,charts = [rows(folder/(part+'.csv')) for part in ('scores','charts')]
    check(len(pool)==8 and len(charts)==8*k,folder)
    for i,r in enumerate(pool):
        ks = charts[k*i:k*(i+1)]
        for col,v in dict(name=name,data_seed=d,seed=s,k=k,trial=i,start=s+100*i).items():
            check(all(t[col]==str(v) for t in [r,*ks]),(folder,col))
        check([int(t['expert']) for t in ks]==list(range(k)) and
              r['anchors'].split()==[t['anchor'] for t in ks] and
              len(set(r['anchors'].split()))==k and sum(int(t['owners']) for t in ks)==5000,folder)
        ok = all(int(t['valid']) for t in ks)
        check(ok==bool(int(r['valid'])),folder)
        for f in ('stress','local',*MODES):
            if ok:
                check(0<=float(r[f])==max(float(t[f]) for t in ks)<float('inf'),(folder,f))
            else:
                check(not r[f],(folder,f))
    return pool,charts


def check_samples(batch,cache,index):
    check(sorted((int(r['draw']),r['mode']) for r in batch)==sorted(product(DRAWS,('soft','hard'))),index)
    for r in batch:
        pair(cache,('noise',r['draw']),r['initial'])
        pair(cache,('clock',index),float(r['switch']))
        check((r['n'],r['steps'])==('5000','100') and 0<=float(r['w1'])<float('inf') and
              max(abs(float(r[f])) for f in ('soft_delta','hard_delta'))<=1.e-5,index)


def check_flow(summary,charts,seams,rec,folder):
    raw,timed = rec
    for field in ('points','owners','top','hermite','over10','top_over10'):
        col = 'frames' if field=='owners' else field
        check(sum(int(r[field]) for r in charts)==int(summary[col]),(folder,col))
    check(len(charts)==int(summary['k']) and int(summary['frames'])==20000 and
          int(summary['double_ok'])<=int(summary['overlap'])<=int(summary['frames']) and
          int(summary['fail'])<=int(summary['switches']) and int(summary['tie_fail'])<=int(summary['valid'])
          and int(summary['overlap'])==int(timed['overlap']),folder)
    all_edges, = [r for r in seams if r['group']==r['domain']=='all']
    for col in ('switches','fail','valid','tie_fail','across_bad'):
        check(summary[col]==all_edges[col],(folder,col))
    for col in ('hard','soft'):
        check(isclose(float(summary[col]),float(raw[col]),abs_tol=1.e-9),(folder,col))
    return dict(summary,pairs=sum(int(r['pairs']) for r in charts),
                disconnected=sum(int(r['components'])>1 for r in charts),
                outside=sum(int(r['points'])-int(r['largest']) for r in charts),
                confirmed=sum(int(r['confirmed']) for r in charts),
                uncovered=int(summary['frames'])-int(summary['covered']))


def check_stages(base,stages,screens):
    check([r['stage'] for r in stages]==['quarter','island'],'Incomplete refinement')
    last = base
    for row,screen in zip(stages,screens):
        k = int(last['k'])
        count = sum(int(r['selected']) for r in screen)
        check([int(r['expert']) for r in screen]==list(range(k)) and
              int(row['before_k'])==k and int(row['selected'])==count and int(row['k'])==k+count and
              row['observations']==base['observations'] and last['gate']==row['before_gate'] and
              float(row['parent_delta'])<=1.e-10 and
              (int(row['head_steps']),int(row['steps']))==((2000,3000) if count else (0,0)),row)
        last = row


def check_intervals(data,expected):
    groups = defaultdict(dict)
    for r in data:
        code = r['left'],r['right'],r['scope']
        groups[code][r['arm']] = r
        for prefix in ('cross','common'):
            check(sum(int(r[prefix+'_'+part]) for part in ('none','one','two'))==int(r['failed']),code)
        check(int(r['available'])<=int(r['other'])<=int(r['failed'])<=int(r['intervals']),code)
    check(len(data)==72 and len(groups)==36,'Missing interval comparisons')
    for (a,b,region),pair in groups.items():
        u,v = pair[a],pair[b]
        check(all(u[f]==v[f] for f in ('intervals','damaged','rescued')) and
              int(u['failed'])-int(v['failed'])==int(u['rescued'])-int(u['damaged']),(a,b,region))
        if region!='all':
            continue
        for arm,extra in ((a,'left'),(b,'right')):
            by = {part:groups[a,b,part][arm] for part in
                  ('all','union','left','right','both','neither')}
            for col in ('intervals','failed','rescued','damaged'):
                values = {f:int(row[col]) for f,row in by.items()}
                check(values['all']==values['union']+values['neither'] and
                      values['union']==values['left']+values['right']+values['both'],arm)
                if col in ('rescued','damaged'):
                    continue
                if col=='intervals':
                    check(values['all']==19990,arm)
                field = 'switches' if col=='intervals' else 'fail'
                check(values['both']+values[extra]==int(expected[arm][field]),(arm,field))
            check(by['all']['tracks']==expected[arm]['tracks'],arm)


def collect_tangent(root,result,cache,tail=False):
    """A matched primary series and one separate, diagnostic initial partition."""
    arm = 'tail' if tail else 'tangent'
    fit,test_set,search,draw = (('basinTail','basinTailEval','basinTailFold','basinTailDraw') if tail else
                                ('basinTangent','basinDerivative','basinJetFold','basinJetDraw'))
    for ref in result['training']:
        n,d,s,m,t = [ref[f] for f in ('name','data_seed','seed','phase','trial')]
        if tail and n!='klein':
            continue
        if ref['arm']=='stress':
            cohort = 'paired'
        elif (n,s,m,ref['arm'])==('klein',11,'diffusion','local'):
            cohort = 'witness'
        else:
            continue
        stem = key(n,d,s,m,t)
        meta = dict(name=n,data_seed=d,seed=s,phase=m,trial=t,cohort=cohort)
        def add(part,records):
            result[arm+'_'+part].extend({**v,**meta} for v in records)
        def previous(part):
            return [r for r in result[part] if all(r[f]==ref[f] for f in
                    ('name','data_seed','seed','phase','trial','arm'))]
        training, = rows(root/fit/stem/'training.csv')
        check(training['arms']==arm,stem)
        check(all(training[f]==ref[f] for f in ('gate','observations','graph','k','edges','steps',
                                                'candidates','batch')) and training['source']==ref['arms'],stem)
        add('training',[training])
        test = root/test_set/stem
        rec = rows(test/'reconstruction.csv')
        old = previous('reconstruction')
        for a,b in zip(old,rec):
            check(all(a[f]==b[f] for f in ('observations','policy','n')),stem)
        check(len(rec)==len(old)==2 and rec[0]['hard']==rec[1]['hard'],stem)
        add('reconstruction',rec)
        if n=='lorenz':
            u,v = rows(test/f'lorenz_{s}_split.csv')
            before, = previous('flow')
            check((u['arm'],v['arm'])==('source','tangent') and all(
                u[f]==v[f]==before[f] for f in ('tracks','switches','inside','overlap','valid','points','k'))
                and all(u[f]==before[f] for f in ('top','top_over10','fail','hard','tie_fail'))
                and rec[0]['logits']==old[0]['logits'],stem)
            cc = [r for r in rows(test/f'lorenz_{s}_charts.csv') if r['arm']=='tangent']
            ss = [r for r in rows(test/f'lorenz_{s}_seams.csv') if r['arm']=='tangent' and r['group']=='all']
            summary = check_flow(v,cc,ss,rec,stem)
            check(int(v['fail'])==int(u['fail'])-int(v['parent_rescued'])+int(v['parent_damaged']),stem)
            add('flow',[summary])
            add('charts',cc)
            add('seams',ss)
        else:
            for part in ('geometry','coarse'):
                new, = rows(test/(part+'.csv'))
                orig, = previous(part)
                check(all(new[f]==orig[f] for f in ('grid','allocated','U_overlap_points','seam_edges',
                                                    'A_pair_opportunities','U_pair_opportunities')),stem)
                check(isclose(float(new['hard']),float(rec[0]['hard']),abs_tol=1.e-9),stem)
                add(part,[new])
            add('mesh',rows(test/'charts.csv'))
            domains = rows(test/'domains.csv')
            prior = previous('domains')
            check(len(domains)==len(prior)==4 and all(all(a[f]==b[f] for f in
                  ('grid','region','checks','third')) for a,b in zip(domains,prior)),stem)
            add('domains',domains)
            normal, = rows(test/'normal.csv')
            base, = previous('normal')
            check(all(normal[f]==base[f] for f in ('owners','directions','observations','projection',
                                                    'h_t_gain','h_w_ratio','h_n_ratio')),stem)
            add('normal',[normal])
            if n in ('torus','klein','mobius'):
                witnesses = root/search/stem
                fold = rows(witnesses/'fold.csv')
                check(len(fold)==2*int(ref['k']),stem)
                add('fold',fold)
                tests = witnesses/'cases.csv'
                if tests.exists():
                    cases = rows(tests)
                    check(len(cases)==2*sum(int(v['collision']) for v in fold if v['arm']=='source'),stem)
                    for a,b in zip(cases[::2],cases[1::2]):
                        check(a['arm']=='source' and b['arm']==arm and
                              a['expert']==b['expert'] and float(a['dz'])<1.e-10 and
                              float(a['dx'])>1.e-5 and a['dx']==b['dx'],stem)
                    add('cases',cases)
        if m=='diffusion':
            samples = rows(root/draw/stem/'samples.csv')
            check_samples(samples,cache,(n,d,s))
            check(all(r['arm']==arm and r['name']==n and int(r['seed'])==s and
                      int(r['data_seed'])==d for r in samples),stem)
            add('samples',samples)
    if tail:
        check(len(result['tail_training'])==len(result['tail_geometry'])==7 and
              len(result['tail_samples'])==24,'Incomplete tail control')
        return
    check(len(result['tangent_training'])==49 and len(result['tangent_samples'])==150 and
          len(result['tangent_geometry'])==31 and len(result['tangent_flow'])==18,'Missing tangent results')


def collect(root,dest):
    result,cache = defaultdict(list),{}
    for (n,d,k),s in product(CASES,SEEDS):
        pool,charts = audit_pool(root/'basinScan'/f'{n}_{d}_{s}',n,d,s,k)
        result['scores'].extend(pool)
        result['covers'].extend(charts)
        for m in MODES:
            plans = winners(pool,m)
            flow = n=='lorenz'
            if flow:
                plans.update(reset=plans['local'],refined=plans['stress'])
            index = (n,d,s)
            exposure = rows(root/'basinExposure'/f'{n}_{d}_{s}_{m}.csv')
            for arm,t in plans.items():
                reset,refined = arm=='reset',arm=='refined'
                r,anchors,arms = choice(pool,n,d,s,m,t,reset)
                group = key(n,d,s,m,t)
                base, = rows(root/('basinReset' if reset else 'basinFit')/group/'training.csv')
                meta = dict(name=n,data_seed=d,seed=s,phase=m,arm=arm,trial=t)
                check(base['arms']==arms and base['observations']==r['observations'] and
                      base['initial_steps']=='6000' and base['steps']=='3000' and
                      base['gate_steps'] in ('0','3000') and int(base['k'])==k and
                      (base['name'],int(base['data_seed']),int(base['seed']),base['mode'],
                       int(base['trial']),int(base['reset']))==(n,d,s,m,t,int(reset)),group)
                pair(cache,('data',n,d),r['observations'])
                pair(cache,('decoder',index,'reset' if reset else m),base['decoder'])
                if arm!='probe':
                    pair(cache,('anchors',index,arm),anchors)
                def add(part,records):
                    result[part].extend({**x,**meta} for x in records)
                if refined:
                    folder = root/'basinRefine'/group
                    stages = rows(folder/'training.csv')
                    screen = [rows(folder/(a+'.csv')) for a in ('quarter','island')]
                    check_stages(base,stages,screen)
                    add('stages',stages)
                    add('quarter',screen[0])
                    add('island',screen[1])
                else:
                    add('training',[dict(base,stress=r['stress'],local=r['local'],probe=r[m])])
                    probe, = [v for v in exposure if v['arms']==arms and int(v['trial'])==t]
                    check(probe['mode']==m and int(probe['seed'])==s and probe['name']==n and
                          int(probe['data_seed'])==d,group)
                    pair(cache,('directions',n,d),tuple(probe[c] for c in ('observations','directions','projection')))
                    add('noise' if flow else 'normal',[probe])
                tag = ('basinCompare' if refined else 'basinResetFlow' if reset else
                       'basinFlow' if flow else 'basinShapes')
                folder = root/tag/group
                rec = rows(folder/'reconstruction.csv')
                raw,timed = rec
                check([v['policy'] for v in rec]==['raw','timed'] and raw['hard']==timed['hard'] and
                      raw['observations']==timed['observations'] and
                      all(int(v['n'])==(20000 if flow else 65536) for v in rec),group)
                pair(cache,('points',n,d),raw['observations'])
                add('reconstruction',rec)
                if flow:
                    active = 'refined' if refined else arms
                    def records(suffix):
                        return [v for v in rows(folder/f'lorenz_{s}_{suffix}.csv') if v['arm']==active]
                    split, = records('split')
                    cc,ss = records('charts'),records('seams')
                    split = check_flow(split,cc,ss,rec,folder)
                    check(split['tracks']==raw['observations'] and raw['test_seed']=='451178' and
                          split['k']==(stages[-1]['k'] if refined else base['k']),group)
                    if refined:
                        parent, = [v for v in rows(folder/f'lorenz_{s}_split.csv') if v['arm']=='stress']
                        for field in ('tracks','switches','fail','top','top_over10','points'):
                            pair(cache,('parent',m,index,field),parent[field])
                    elif arm=='stress':
                        for field in ('tracks','switches','fail','top','top_over10','points'):
                            pair(cache,('parent',m,index,field),split[field])
                    witnesses = rows(folder/'replay.csv')
                    check(all(v['point']==v['replay_point'] and v['arm']==active and
                              v['mode']==m and v['test_seed']=='451177' for v in witnesses),group)
                    pair(cache,('cases',index),[v['point'] for v in witnesses])
                    add('replay',witnesses)
                    add('flow',[split])
                    add('charts',cc)
                    add('seams',[r for r in ss if r['group']=='all' or refined])
                else:
                    g, = rows(folder/'geometry.csv')
                    c = rows(folder/'charts.csv')
                    check(int(g['grid'])==192 and int(g['allocated'])==k and all(
                        isclose(float(g[field]),float(raw[field]),abs_tol=1.e-9)
                        for field in ('hard','soft')),group)
                    for domain in ('A','U'):
                        subset = [r for r in c if r['domain']==domain]
                        check(len(subset)==int(g[domain+'_active']) and
                              all(sum(int(r[f]) for r in subset)==int(g[domain+'_'+f])
                                  for f in ('vertices','components','flips','overlap_pairs')),group)
                    add('geometry',[g])
                    add('mesh',c)
                    edges = root/'basinEdges'/group
                    coarse, = rows(edges/'coarse.csv')
                    domains = rows(edges/'domains.csv')
                    check(coarse['grid']=='96' and coarse['allocated']==g['allocated'] and
                          [v['grid']+v['region'] for v in domains]==['96band','96tie','192band','192tie']
                          and all(isclose(float(coarse[f]),float(g[f]),abs_tol=1.e-9) for f in
                                  ('hard','soft','support')),group)
                    for v,u in zip((coarse,g),domains[1::2]):
                        check(int(u['checks'])==2*int(v['seam_edges']),group)
                    add('coarse',[coarse])
                    add('domains',domains)
                    if n in ('torus','klein','mobius') and any(int(g[z+'_flips']) or
                            g[z+'_pl_active']!=g[z+'_pl_pass'] for z in ('A','U')):
                        folds = rows(root/'basinFold'/(group+'.csv'))
                        check(len(folds)==k and [int(r['expert']) for r in folds]==list(range(k)),group)
                        for v in folds:
                            if int(v['singular']):
                                check(float(v['sigma'])<1.e-8 and float(v['margin'])>-.5 and
                                      float(v['left_det'])*float(v['right_det'])<0,group)
                            if int(v['collision']):
                                check(int(v['singular']) and float(v['x_distance'])>1.e-5 and
                                      min(float(v['margin0']),float(v['margin1']))>-.5 and
                                      float(v['z_distance'])<1.e-10 and float(v['decoded_distance'])<1.e-8,group)
                        add('fold',folds)
                if m=='diffusion' and not reset:
                    tag = 'basinRefDraw' if refined else 'basinDraw'
                    samples = rows(root/tag/group/'samples.csv')
                    check_samples(samples,cache,index)
                    check(all(v['name']==n and v['data_seed']==str(d) and v['seed']==str(s)
                              and v['arm']==('refined' if refined else arms) for v in samples),group)
                    add('samples',samples)
    old = rows(HERE/'results/island_split.csv')
    triggered = {(int(v['data_seed']),int(v['seed']),v['mode']):int(v['triggered'])
                 for v in rows(HERE/'results/island_training.csv') if v['arm']=='island'}
    for (_,d,_),s,m in product(CASES[:3],SEEDS,MODES):
        interval = rows(root/'basinBridge'/f'{d}_{s}_{m}.csv')
        expected = {v['arm']:v for v in result['flow'] if (v['data_seed'],v['seed'],v['phase'])==(d,s,m)}
        label = 'island' if triggered[d,s,m] else 'quarter'
        expected['island'], = [v for v in old if (v['data_seed'],v['seed'],v['mode'],v['arm'],v['test_seed'])
                              ==(str(d),str(s),m,label,'451178')]
        check_intervals(interval,expected)
        result['intervals'].extend(interval)
    for m,a in product(MODES,('first','stress','local','probe','reset','refined')):
        pts = [r['point'] for r in result['replay'] if (r['phase'],r['arm'])==(m,a)]
        check(len(pts)==len(set(pts))==32,(m,a))
    check(len(result['geometry'])==120 and len(result['flow'])==108 and
          len(result['samples'])==630,'Incomplete comparison')
    collect_tangent(root,result,cache)
    collect_tangent(root,result,cache,tail=True)
    result['trace'] = rows(root/'basinTrace/trace.csv')
    check(len(result['trace'])==193*len(result['tangent_cases']),'Incomplete collision arcs')
    extra = rows(root/'basinTailTrace/trace.csv')
    check(len(extra)*2==193*len(result['tail_cases']),'Incomplete tail traces')
    result['trace'].extend(extra)
    result['case'] = rows(root/'basinCase/case.csv')
    pair_rows = [v for v in result['case'] if v['arm']=='refined' and int(v['top'])]
    check(len(pair_rows)==2 and all(float(v['code_gap'])<1.e-10 for v in pair_rows) and
          len({v['point'] for v in result['case']})==1,'Missing paired Lorenz contact')
    dest.mkdir(parents=True,exist_ok=True)
    for part,records in result.items():
        table(dest/f'basin_{part}.csv',records)
    return result


if __name__=='__main__':
    collect(HERE/'out',HERE/'results')
