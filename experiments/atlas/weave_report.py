"""Publish only complete paired WEAVE experiments."""
import math
from itertools import product

from report import HERE,rows,table
from slope_gate_report import SITE,MODEL,check
from slope_pair_report import unique,key
from weave_run import POLICIES,TAGS,jobs,stem


def paired(g):
    check(len(g)==len(POLICIES) and {r['policy'] for r in g}==set(POLICIES),'policies')
    data = {r['policy']:r for r in g}
    base = data['metric']
    fixed = (*MODEL,'n','k','edges','tracks','unavailable','test_seed','states','train_n',
             *(k for k in base if k.startswith('before_')))
    for name,r in data.items():
        b,a,u = map(float,key(r,('beta','alpha','multiplier')))
        check(1<=b<math.inf and 0<=a<math.inf and 0<u<=1 and key(r,fixed)==key(base,fixed),name)
        if name in ('metric','gain','tilt'):
            check(a==0 and (name!='metric' or b==1),name)
        if name not in ('wide','full'):
            check(u==1,name)
        n,k = int(r['n']),int(r['k'])
        check(0<=int(r['train_double_ok'])<=int(r['train_overlap'])<=int(r['train_n'])
              and all(0<=float(r[f])<math.inf for f in ('soft','hard','after_worst')),name)
        check(0<=int(r['changed'])<=n and
              int(r['rescued'])-int(r['damaged'])==int(r['before_bad'])-int(r['after_bad']) and
              int(r['rescued'])+int(r['damaged'])<=int(r['changed']),name)
        v = {f[6:]:int(y) for f,y in r.items() if f.startswith('after_') and f!='after_worst'}
        check(0<=int(r['unavailable'])<=n-v['covered']<=v['bad']<=n and
              0<=v['double_ok']<=min(v['overlap'],v['covered']) and
              v['overlap']<=n and n+v['overlap']<=v['points']<=n+(k-1)*v['overlap'] and
              0<=v['inside']<=v['switches']<=int(r['edges']) and 0<=v['fail']<=v['switches'],name)
        for prefix,size in [('band_',v['points']),('top_',n)]:
            parts = v[prefix+'components']
            main = v[prefix+'active']
            check(1<=main<=k and 0<=parts-main<=v[prefix+'off_main']<=size-main,prefix)
        for f in ('edges','before_fail','after_fail','rescued','damaged'):
            union = sum(int(r[x+'_'+f]) for x in ('left','right','both'))
            check(union==int(r['union_'+f]) and union+int(r['neither_'+f])==int(r['all_'+f]),f)
        check(int(r['edges'])==int(r['all_edges']) and
              int(r['right_edges'])+int(r['both_edges'])==v['switches'] and
              int(r['right_after_fail'])+int(r['both_after_fail'])==v['fail'],name)
        if name=='metric':
            check(int(r['changed'])==0 and all(r[f]==r[f.replace('before_','after_')]
                  for f in r if f.startswith('before_')),name)
    for parent,wide in [('relative','wide'),('graph','full')]:
        a,b = data[parent],data[wide]
        fields = ('alpha','beta','hard','after_top_active','after_top_components','after_top_off_main',
                  'after_fail','after_switches','after_bad','changed')
        check(key(a,fields)==key(b,fields) and int(b['train_overlap'])>=int(base['train_overlap'])
              and all(int(b[f])>=int(a[f]) for f in ('after_covered','after_overlap','after_points',
                          'after_double_ok','train_overlap','train_double_ok')),wide)
    return data


def meshes(batch,index):
    records = unique(batch,('policy','domain','expert'))
    ref = index['metric']
    k = int(ref['k'])
    check(set(records)==set(product(POLICIES,('A','U'),map(str,range(k)))),ref['stem'])
    for (policy,zone,j),r in records.items():
        check(key(r,MODEL)==key(ref,MODEL) and r['states']==ref['states']
              and float(r['margin'])==(.5 if zone=='U' else 0.),j)
        if not int(r['pieces']):
            check(r['pl_pass']=='0',j)
            continue
        check(all(int(r[x])>=0 for x in ('cuts','pieces','components','boundaries','degenerate',
                  'folds','split_links','uncertain','contacts')),j)
        ok = int(r['disk'])
        edges = '2' if r['name']=='circle' else '1'
        check(ok in (0,1) and (not ok or (r['components']==r['euler']=='1' and
              r['boundaries']==edges and not int(r['uncertain']) and not int(r['split_links']))) and
              int(r['pl_pass'])==(ok and not any(int(r[f]) for f in ('folds','contacts','degenerate'))),j)


def fixed(batch,examples,alternatives,index):
    sites = unique(batch,(*SITE,'policy'))
    check(set(sites)=={(*s,p) for s in examples for p in POLICIES},'physical witnesses')
    for (*loc,p),r in sites.items():
        ref = examples[tuple(loc)]
        k = r['expert']
        a,b = r['left'],r['right']
        check(key(r,MODEL)==key(index[p],MODEL) and r['point']==ref['point'] and
              r['test_seed']=='451195' and int(r['different'])==(a!=b) and
              int(r['original'])==(a==b==k) and
              int(r['shared'])==(max(float(r['margin_a']),float(r['margin_b']))<.5) and
              int(r['accurate'])==(max(float(r['error_a']),float(r['error_b']))<=.05) and
              int(r['removed'])==(a!=b and r['accurate']=='1' and r['shared']=='0'),loc)
        for side,winner in [('a',a),('b',b)]:
            old = alternatives[(*loc,winner)]
            check(abs(float(r['error_'+side])-float(old['err_'+side]))<1.e-11 and
                  r['risk_'+side]==ref['risk_'+side] and float(r['margin_'+side])>=0.,loc)
        if p=='metric':
            check(r['original']=='1',loc)
        r.update(distance=ref['distance'],gap=ref['gap'])


def study(src):
    base = src/'weaveStudy'
    models = rows(HERE/'results/echo_merge_branches.csv')
    archive = rows(HERE/'results/slope_gate.csv')
    firm = {r['stem']:r for r in archive if r['policy']=='gain'}
    sites = rows(HERE/'results/slope_gate_fixed.csv')
    alternatives = unique([r for r in rows(HERE/'results/slope_alternatives.csv')
                           if r['update']=='firm'],(*SITE,'chart'))
    result = dict(study=[],mesh=[],fixed=[])
    states = {}
    for model in models:
        s = model['stem']
        path = base/s
        summary = rows(path/'summary.csv')
        index = paired(summary)
        ref = index['metric']
        old = firm.get(s,model)
        check(key(ref,MODEL)==key(old,MODEL) and ref['k']==model['k'] and
              len(bytes.fromhex(ref['states']))==32,s)
        if s in firm:
            check(index['gain']['beta']==old['beta'],s)
        group = ref['name'],ref['data_seed']
        check(states.setdefault(group,ref['states'])==ref['states'],group)
        result['study'].extend(summary)
        if model['name']!='lorenz':
            check(ref['test_seed']=='0' and ref['tracks']=='0',s)
            batch = rows(path/'mesh.csv')
            meshes(batch,index)
            result['mesh'].extend(batch)
        else:
            check(ref['test_seed']=='451198' and ref['tracks']=='10' and ref['n']=='20000',s)
            if model['phase']=='diffusion':
                examples = unique([r for r in sites if r['stem']==s and r['policy']=='metric'],SITE)
                batch = rows(path/'fixed.csv')
                fixed(batch,examples,alternatives,index)
                result['fixed'].extend(batch)
    check(len(set(states.values()))==8 and len(result['fixed'])==18*len(POLICIES),'cohorts')
    return result


def parts(rows0,reference):
    entries = unique(rows0,('policy','neighbors','domain','expert'))
    k = int(reference['metric']['k'])
    check(set(entries)==set(product(POLICIES,('8','16','32'),('A','U'),map(str,range(k)))),'parts')
    for p,domain in product(POLICIES,('A','U')):
        ref = reference[p]
        n = int(ref['n'])
        weight = 'top' if domain=='A' else 'band'
        count = n if domain=='A' else int(ref['after_points'])
        last = [n]*k
        for degree in ('8','16','32'):
            current = [entries[p,degree,domain,str(i)] for i in range(k)]
            check(sum(int(r['points']) for r in current)==count,p)
            for i,r in enumerate(current):
                check(key(r,(*MODEL,'states'))==key(ref,(*MODEL,'states')),p)
                num,off,size = map(int,key(r,('parts','off','points')))
                check(0<=num<=last[i] and 0<=off<=size<=n and (num==0)==(size==0),i)
                last[i] = num
                if not num:
                    continue
                check(int(r['main'])+off==size and num-1<=off and
                      int(r['same'])+int(r['demoted'])+int(r['new'])==off and
                      0<=int(r['small'])<=off and 0<=int(r['bad'])<=off and
                      0<=int(r['changed'])<=off and 0<=int(r['second'])<=min(off,int(r['main'])),i)
                if p=='metric':
                    check(int(r['same'])==off and int(r['changed'])==0,i)
                if off:
                    check(0<=int(r['index'])<n and 0<=float(r['mean_error'])<=float(r['max_error'])
                          and 0<=float(r['mean_gap'])<.5,i)
            if degree=='8':
                for field,label in [('parts','components'),('off','off_main')]:
                    check(sum(int(r[field]) for r in current)==int(ref[f'after_{weight}_{label}']),field)


def shape(geometry,domains,reference):
    summary = unique(geometry,('policy',))
    checks = unique(domains,('policy','region','grid'))
    check(set(summary)==set(product(POLICIES)) and
          set(checks)==set(product(POLICIES,('band','tie'),('96','192'))),'analytic grids')
    for (p,),r in summary.items():
        v = reference[p]
        check(key(r,MODEL)==key(v,MODEL) and r['allocated']==v['k'] and
              int(r['mesh_points'])>=9216 and int(r['seam_edges'])>0 and
              0<=float(r['seam_overlap'])<=float(r['seam_both_ok'])<=1 and
              0<=int(r['outside'])<=int(r['ordered_pairs']) and
              0<=int(r['U_double_ok_points'])<=int(r['U_overlap_points'])<=int(r['mesh_points']),p)
        for domain in ('A','U'):
            check(0<=int(r[domain+'_pl_pass'])<=int(r[domain+'_pl_active'])<=int(v['k']) and
                  0<=float(r[domain+'_sigma_min'])<=float(r[domain+'_sigma_max'])<math.inf,domain)
        for region,grid in product(('band','tie'),('96','192')):
            a = checks[p,region,grid]
            n = int(a['checks'])
            check(key(a,MODEL)==key(v,MODEL) and n>0 and
                  0<=int(a['both_bad'])<=min(int(a['across_bad']),int(a['outside'])) and
                  max(int(a['direct_bad']),int(a['across_bad']),int(a['outside']))<=n and
                  0<=int(a['core_exit'])<=int(a['core'])<=n and
                  0<=int(a['outer_exit'])<=int(a['outer'])<=n and
                  int(a['core_exit'])+int(a['outer_exit'])<=int(a['outside']),p)
            if region=='tie':
                check(n==int(a['core']) and n%2==0 and
                      (grid!='96' or n==2*int(r['seam_edges'])),p)
            if region=='band' and grid=='96':
                check(a['checks']==r['ordered_pairs'] and a['outside']==r['outside'],p)


def detail(src,batch):
    index = unique(batch,('stem','policy'))
    out = dict(parts=[],geometry=[],domains=[])
    for (label,p),row in index.items():
        if p!='metric':
            continue
        ref = {k:index[label,k] for k in POLICIES}
        if row['name']=='lorenz':
            group = rows(src/'weaveParts'/label/'parts.csv')
            parts(group,ref)
            out['parts'].extend(group)
        else:
            path = src/'weaveShape'/label
            geom,dom = rows(path/'geometry.csv'),rows(path/'domains.csv')
            shape(geom,dom,ref)
            out['geometry'].extend(geom)
            out['domains'].extend(dom)
    return out


def collect(src=HERE/'out',dest=HERE/'results'):
    import weave_bias_report
    import weave_contact_report,weave_flow_report,weave_draw_report
    import weave_union_report,weave_field_report,weave_series_report,weave_scores,weave_tail_report
    for tag in TAGS:
        required = [stem(t) for t in jobs(tag,'archive')]
        found = {p.parent.name for p in (src/tag).glob('*/*.csv')}
        check(len(required)==len(found) and set(required)==found,tag)
    data = study(src)
    data.update(detail(src,data['study']))
    data.update(weave_flow_report.collect_roots(src))
    for module in (weave_contact_report,weave_flow_report,weave_draw_report):
        reports = module.collect(src)
        check(data.keys().isdisjoint(reports.keys()),module.__name__)
        data.update(reports)
    ref = unique(data['study'],('stem','policy'))
    data.update(weave_union_report.collect(src,data['contact']))
    data.update(weave_tail_report.collect(src,data))
    data.update(weave_bias_report.collect(src))
    data.update(weave_field_report.collect(src))
    data.update(weave_series_report.collect(src))
    data.update(weave_scores.collect(src,data))
    for label in ('contact','flow','samples'):
        for r in data[label]:
            v = ref[r['stem'],r['policy']]
            check(key(r,MODEL)==key(v,MODEL) and
                  key(r,('beta','alpha','multiplier'))==key(v,('beta','alpha','multiplier')),label)
    for label,g in data.items():
        if label in ('parts','mesh','flow_cases','domains','physical','seams'):
            # The model, input and trajectory hashes are in the corresponding
            # summary table. Keep the stem and identifiers for a lossless join.
            omit = ('weight','observations','states','trajectory','tracks','name','seed','data_seed','trial')
            g = [{k:v for k,v in r.items() if k not in omit} for r in g]
        table(dest/f'weave_{label}.csv',g)
    return data


if __name__=='__main__':
    collect()
