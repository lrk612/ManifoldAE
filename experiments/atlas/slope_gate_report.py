"""Check the training-only gate calibration and replay fixed physical collision points."""
from collections import Counter
from itertools import product
from math import isfinite,sqrt

from report import rows,table
from slope_pair_report import contacts,key,unique


POLICIES = ('metric','gain','rank')
MODEL = ('stem','name','data_seed','seed','phase','trial','weight','observations')
FIT = MODEL+('beta','loss0','loss1','available','train_bad')
META = FIT+('policy','test_seed','states')
SITE = ('stem','expert','first','second')


def check(ok,where):
    if not ok:
        raise ValueError(f'Inconsistent gate result: {where}')


def calibration(r):
    beta,a,b = map(float,key(r,('beta','loss0','loss1')))
    # Cross entropy is nonnegative, and the unit quadratic makes the objective
    # strongly convex. The improvement also bounds the displacement from 1.
    q = .5*(beta-1.)*(beta-1.)
    check(1<=beta and 0<=q<=b and b+q<=a+1.e-8 and isfinite(a) and
          (beta>1 or a==b) and 0<=5000-int(r['available'])<=int(r['train_bad'])<=5000,r['stem'])


def paired(r,ref):
    n,k,e = map(int,key(r,('n','k','edges')))
    fields = FIT+('n','k','edges','tracks','unavailable','test_seed','states','all_before_fail')
    check(key(r,fields)==key(ref,fields) and e==int(r['all_edges']) and
          all(r[f]==ref[f] for f in ref if f.startswith('before_')) and
          all(0<=float(r[f])<float('inf') for f in ('soft','hard','before_worst','after_worst')),r['stem'])
    if r['policy']=='metric' or (r['policy']=='gain' and float(r['beta'])==1.):
        check(int(r['changed'])==0 and all(r[f]==r[f.replace('before_','after_')]
              for f in r if f.startswith('before_')) and key(r,('soft','hard'))==key(ref,('soft','hard')),r['policy'])
    check(0<=int(r['rescued'])<=int(r['before_bad'])-int(r['unavailable']) and
          0<=int(r['damaged'])<=n-int(r['before_bad']) and
          int(r['rescued'])+int(r['damaged'])<=int(r['changed'])<=n and
          int(r['before_bad'])-int(r['after_bad'])==int(r['rescued'])-int(r['damaged']),r['policy'])
    for side,extra in [('before','left'),('after','right')]:
        a = {f[len(side)+1:]:int(v) for f,v in r.items() if f.startswith(side+'_') and not f.endswith('_worst')}
        check(0<=int(r['unavailable'])<=n-a['covered']<=a['bad']<=n and
              0<=a['double_ok']<=min(a['overlap'],a['covered']) and
              n+a['overlap']<=a['points']<=n+(k-1)*a['overlap'] and a['overlap']<=n and
              0<=a['inside']<=a['switches']==int(r['both_edges'])+int(r[extra+'_edges']) and
              a['fail']==int(r['both_'+side+'_fail'])+int(r[extra+'_'+side+'_fail']),side)
        for domain,size in [('top_',n),('band_',a['points'])]:
            active,parts,out = [a[domain+f] for f in ('active','components','off_main')]
            check(1<=active<=k and 0<=parts-active<=out<=size-active,domain)
    for f in ('edges','before_fail','after_fail','rescued','damaged'):
        union = sum(int(r[g+'_'+f]) for g in ('both','left','right'))
        check(union==int(r['union_'+f]) and union+int(r['neither_'+f])==int(r['all_'+f]),f)
    for g in ('both','left','right','neither','union','all'):
        total,a,b,u,v = [int(r[g+'_'+f]) for f in ('edges','before_fail','after_fail','rescued','damaged')]
        check(0<=u<=a and 0<=v<=b and a-b==u-v and a+v<=total,g)


def replay(group,example,alternatives):
    """A site's old score gaps and errors for every possible winner are archived."""
    ref,gain,rank = [group[p] for p in POLICIES]
    k = example['expert']
    check(example['test_seed']=='451195' and ref['left']==ref['right']==example['left']==example['right']==k
          and all(abs(float(ref[f])-float(example[f]))<=1.e-12 for f in ('error_a','error_b')) and
          key(ref,SITE+('weight','seed','trial','data_seed'))==key(example,SITE+('weight','seed','trial','data_seed'))
          and len(bytes.fromhex(ref['point']))==32,ref['stem'])
    for r in (ref,gain,rank):
        a,b = r['left'],r['right']
        check(key(r,SITE+FIT+('point','risk_a','risk_b'))==key(ref,SITE+FIT+('point','risk_a','risk_b')) and
              int(r['original'])==(a==b==k) and int(r['different'])==(a!=b) and
              int(r['shared'])==(max(float(r['margin_a']),float(r['margin_b']))<.5) and
              int(r['accurate'])==(max(float(r['error_a']),float(r['error_b']))<=.05),k)
        for side,winner in [('a',a),('b',b)]:
            margin = float(r['margin_'+side])
            check(0<=margin<float('inf') and (winner!=k or margin==0.) and winner in alternatives,k)
            delta = abs(float(r['error_'+side])-float(alternatives[winner]['err_'+side]))
            check(delta<=1.e-12,k)
            r['error_delta_'+side] = delta
        # The 2-row and 51-row GEMM hashes are independently replayed in slope_point.
        r.update(test_seed=example['test_seed'],example_point=example['point'],
                 same_point=int(r['point']==example['point']),distance=example['distance'],gap=example['gap'])
    for side,label in [('a','left'),('b','right')]:
        # Rank reveals the minimum risk. Compare the gain winner against both
        # the original expert and the minimum-risk contender.
        q = float(ref['risk_'+side])
        gap = float(rank['margin_'+side])
        check(0<=q<float('inf') and gap<=(q/.0125)**2+1.e-8,side)
        low = sqrt(max(0.,q*q-gap*.0125**2))
        benefit = (float(ref['beta'])-1.)*(max(q-.025,0.)**2-max(low-.025,0.)**2)/.0125**2
        def old(v):
            return float(alternatives[v[label]]['gap_'+side])
        margin = float(gain['margin_'+side])
        check(benefit-old(rank)-1.e-7<=margin<=benefit-old(gain)+1.e-7,side)


def contact_scan(r,group,parents):
    # Counts before sibling deduplication. The archived pair checker also
    # checks both ODE evaluations, margins, chart ownership and worst distances.
    k,e = len(parents),19990
    seg,pairs,chords,roots = map(int,key(r,('segments','pairs','chords','roots')))
    check(0<=seg<=k*e==seg+int(r['skipped_segments']) and
          0<=roots<=chords<=pairs<=k*(e*(e-1)//2-10*1998)==pairs+int(r['skipped_pairs']) and
          pairs-chords==int(r['unrefined_pairs']) and chords-roots==int(r['rejected']),r['stem'])
    for prefix,f in [('', 'hermite'),('top_', 'top')]:
        x,y = int(r[prefix+'over05']),int(r[prefix+'over10'])
        d = float(r[prefix+'distance'])
        check(0<=y<=x<=int(r[f])<=roots and (d>.05)==bool(x) and (d>.10)==bool(y),f)
    check(int(r['top'])<=int(r['hermite']) and all(float(r['top_'+f])<=float(r[f])
          for f in ('distance','over05','over10')),r['stem'])
    contacts(dict(r,ode_checked=r['checked'],ode_confirmed=r['confirmed'],
                  ode_top=r['confirmed_top']),group,parents)


def mesh(group):
    charts = unique(group,('domain','expert'))
    check(set(charts)==set(product(('A','U'),map(str,range(8)))),'mesh charts')
    for (zone,k),r in charts.items():
        if not r.get('pieces'):
            check(r['pl_pass']=='0',k)
            continue
        check(float(r['margin'])==(.5 if zone=='U' else 0.) and
              all(int(r[f])>=0 for f in ('pieces','cuts','components','boundaries','split_links',
                                         'uncertain','degenerate','folds','contacts')),k)
        disk = int(r['disk'])
        check(disk in (0,1) and (not disk or (r['components']==r['boundaries']==r['euler']=='1'
              and r['split_links']==r['uncertain']=='0')) and int(r['pl_pass'])==
              (disk and not any(int(r[f]) for f in ('degenerate','folds','contacts'))),k)


def collect(root,dest,output):
    def firm(tag):
        return [v for v in output[tag] if v['update']=='firm']
    models = {v['stem']:v for v in firm('training')}
    parents = {r['stem']:list(map(int,r['parents'].split())) for r in firm('flow')}
    sites = unique(firm('examples'),SITE)
    alternatives = unique(firm('alternatives'),SITE+('chart',))
    excluded = {v['trajectory'] for v in output['flow']}|{v['tracks'] for v in output['pair']}
    base = root/'slopeGate'
    check(Counter(v['name'] for v in models.values())=={'lorenz':18,'klein':4} and len(sites)==18 and
          {p.parent.name for p in base.glob('*/summary.csv')}==set(models),base)
    result = dict(gate=[],gate_mesh=[],gate_fixed=[],gate_contacts=[])
    draws = {}
    for stem,train in sorted(models.items()):
        folder = base/stem
        summary = rows(folder/'summary.csv')
        index = {r['policy']:r for r in summary}
        check(len(summary)==3 and set(index)==set(POLICIES),stem)
        ref = index['metric']
        check(key(ref,MODEL)==key(train,MODEL) and len(bytes.fromhex(ref['states']))==32,stem)
        calibration(ref)
        lorenz = ref['name']=='lorenz'
        draw = ref['name'],ref['data_seed']
        check(draws.setdefault(draw,ref['states'])==ref['states'] and ref['states'] not in excluded,stem)
        if lorenz:
            check((ref['test_seed'],ref['n'],ref['tracks'],ref['edges'])==('451197','20000','10','19990')
                  and int(ref['k'])==len(parents[stem]),stem)
        else:
            check((ref['test_seed'],ref['n'],ref['tracks'],ref['k'])==('0',str(192**2),'0','8')
                  and 4*192**2<=int(ref['edges'])<=8*192**2,stem)
        tag = 'contacts' if lorenz else 'mesh'
        data = rows(folder/(tag+'.csv'))
        check(all(v['policy'] in index and key(v,META)==key(index[v['policy']],META) for v in data),stem)
        for policy,r in index.items():
            paired(r,ref)
            group = [v for v in data if v['policy']==policy]
            if not lorenz:
                mesh(group)
            elif policy!='rank':
                contact_scan(r,group,parents[stem])
            else:
                check(not group and not r.get('checked'),stem)
        result['gate'].extend(summary)
        result['gate_'+tag].extend(data)
        if lorenz and ref['phase']=='diffusion':
            fixed = rows(folder/'fixed.csv')
            check(all(key(v,FIT)==key(ref,FIT) for v in fixed),stem)
            by_site = unique(fixed,SITE+('policy',))
            expected = [loc for loc in sites if loc[0]==stem]
            check(len(expected)==2 and set(by_site)=={(*loc,p) for loc in expected for p in POLICIES},stem)
            for loc in expected:
                group = {p:by_site[(*loc,p)] for p in POLICIES}
                lookup = {str(i):alternatives[(*loc,str(i))] for i in range(int(ref['k']))}
                replay(group,sites[loc],lookup)
            result['gate_fixed'].extend(fixed)
    check(len(set(draws.values()))==4 and len(result['gate_fixed'])==54,'gate draws')
    for label,batch in result.items():
        table(dest/f'slope_{label}.csv',batch)
    return result
