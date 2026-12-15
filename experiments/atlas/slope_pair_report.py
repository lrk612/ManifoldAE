"""Pair the independent Lorenz scan with prior controls and fixed ODE witnesses."""
from collections import defaultdict
from itertools import product
from math import isfinite

from report import HERE,rows,table
from slope_flow_report import references as flow_references
from slope_run import UPDATES,comparison


TEST = '451195'
ARMS = ('base','head','decoder','anchor',*UPDATES)
META = ('stem','name','data_seed','seed','phase','trial','test_seed','update','weight')
COUNTS = ('covered','bad','overlap','double_ok','inside','switches','fail')
SITE = ('source','source_seed','expert','first','second')


def check(ok,where):
    if not ok:
        raise ValueError(f'Unpaired Lorenz collision audit: {where}')


def key(r,cols):
    return tuple(r[k] for k in cols)


def unique(batch,cols):
    items = {key(r,cols):r for r in batch}
    check(len(items)==len(batch),('duplicate',cols))
    return items


def cohorts():
    """Two disjoint physical replay sources. Source expert numbers are labels only."""
    fixed = defaultdict(list)
    for r in rows(HERE/'results/island_replay.csv'):
        if (r['arm'],r['mode'],r['test_seed'])==('quarter','diffusion','451177'):
            check(r['src']==r['dst']==r['expert'] and float(r['code_gap'])<1.e-10,r['point'])
            fixed[r['data_seed'],r['seed']].append(dict(r,source='quarter',source_seed=r['test_seed']))
    for r in rows(HERE/'results/chord_transfer_charts.csv'):
        if (r['mode']=='diffusion' and r['arm']=='difference' and r['confirmed']=='1'
                and float(r['restart_distance'])-float(r['restart_decoded'])>.10):
            check(r['restart_valid']==r['restart_both_top']=='1',r['expert'])
            fixed[r['data_seed'],r['seed']].append(dict(r,source='severe',source_seed=r['test_seed'],
                first=r['top_first'],second=r['top_second'],u=r['restart_u'],v=r['restart_v'],
                distance=r['restart_distance']))
    check(len(fixed)==9 and [sum(r['source']==s for g in fixed.values() for r in g)
          for s in ('quarter','severe')]==[32,29],'replay archive')
    return {k:unique(g,SITE) for k,g in fixed.items()}


def owners(r,parents):
    a,b = int(r['src']),int(r['dst'])
    check(0<=min(a,b)<=max(a,b)<len(parents) and
          (parents[a],parents[b])==(int(r['src_parent']),int(r['dst_parent'])),'lineage')
    return a,b


def replay(row,batch,expected,parents,cache):
    actual = unique(batch,SITE)
    check(actual.keys()==expected.keys(),'missing replay points')
    for loc,r in actual.items():
        ref = expected[loc]
        a,b = owners(r,parents)
        values = key(r,('point','replay_point','distance'))
        check(cache.setdefault(loc,values)==values and r['source_seed']!=TEST
              and len(r['replay_point'])==64 and r['point']==ref.get('point',r['replay_point'])
              and all(float(r[q])==float(ref[q]) for q in 'uv')
              and abs(float(r['distance'])-float(ref['distance']))<=1.e-7,loc)
        left,right = float(r['left']),float(r['right'])
        shared = bool(r['shared_gap'])
        good = max(left,right)<.05
        check(0<=min(left,right) and isfinite(left) and isfinite(right) and (a!=b or shared)
              and (not shared or 0<=float(r['shared_gap'])<float('inf'))
              and int(r['distinct'])==(a!=b) and int(r['accurate'])==good and int(r['shared'])==shared
              and int(r['isolated'])==(a!=b and good and not shared)
              and int(r['collision'])==(shared and float(r['shared_gap'])<1.e-9),loc)
    for label in ('quarter','severe'):
        group = [r for r in batch if r['source']==label]
        check(len(group)==int(row[label])>0 and all(int(row[label+'_'+k])==sum(int(r[k]) for r in group)
              for k in ('accurate','isolated','shared','collision')),label)
        for r in group:
            r['worst_endpoint'] = max(float(r['left']),float(r['right']))
            r['worst_in_cohort'] = int(r['worst_endpoint']==max(
                max(float(v['left']),float(v['right'])) for v in group))


def summary(row,parents,anchor=None):
    loc = row['stem'],row['update']
    n,e,k = map(int,key(row,('n','edges','k')))
    check(n==20000 and e==19990 and k==len(parents) and
          list(map(int,row['lineage'].split()))==parents,loc)
    if anchor:
        check(row['tracks']==anchor['trajectory'] and key(row,COUNTS)==key(anchor,COUNTS),loc)
    covered,bad,overlap,double,inside,switches,fail = map(int,key(row,COUNTS))
    parent,child,pf,cf = map(int,key(row,('parent_switches','child_switches','parent_fail','child_fail')))
    safe,ok = int(row['safe']),int(row['both_ok'])
    check(0<=int(row['unavailable'])<=bad<=n and n-bad<=covered<=n-int(row['unavailable'])
          and 0<=double<=min(covered,overlap)<=max(covered,overlap)<=n
          and n+overlap<=int(row['points'])<=n+(k-1)*overlap and fail<=int(row['all_fail'])<=e
          and 0<=pf<=parent and 0<=cf<=child and parent+child==switches<=e and pf+cf==fail
          and ok==switches-fail and 0<=safe<=min(ok,inside)<=max(ok,inside)<=switches
          and safe>=ok+inside-switches,loc)
    # Denominators precede sibling deduplication. No edge spans separate tracks.
    seg,pairs,chords,roots = map(int,key(row,('segments','pairs','chords','roots')))
    check(0<=seg<=k*e==seg+int(row['skipped_segments'])
          and 0<=roots<=chords<=pairs<=k*(e*(e-1)//2-10*1998)==pairs+int(row['skipped_pairs'])
          and pairs-chords==int(row['unrefined_pairs']) and chords-roots==int(row['rejected'])
          and roots==int(row['ode_checked'])+int(row['ode_unchecked']),loc)
    for prefix,count in [('', 'hermite'),('top_', 'top')]:
        n5,n10 = int(row[prefix+'over05']),int(row[prefix+'over10'])
        mx = float(row[prefix+'distance'])
        check(0<=n10<=n5<=int(row[count])<=roots and (mx>.05)==bool(n5) and (mx>.10)==bool(n10),loc)
    check(int(row['top'])<=int(row['hermite']) and all(
          float(row['top_'+k])<=float(row[k]) for k in ('over05','over10','distance')),loc)


def contacts(row,batch,parents):
    # The evaluator retains the two worst candidate and two worst Top1 roots, deduplicated.
    unique(batch,('expert','first','second'))
    check(len(batch)==int(row['ode_checked'])<=min(4,int(row['roots'])),'ODE denominator')
    for r in batch:
        k,i,j = map(int,key(r,('expert','first','second')))
        check(0<=k<len(parents) and int(r['parent'])==parents[k] and
              0<=i<j-1<19999 and max(i%2000,j%2000)<1999 and 0<=float(r['code_gap'])<1.e-9
              and 1.e-5<float(r['distance'])<float('inf') and r['both_top'] in ('0','1')
              and all(1.e-6<float(r[k])<1-1.e-6 for k in 'uv'),(k,i,j))
        for prefix in ('dense_','restart_'):
            a,b = int(r[prefix+'owner_a']),int(r[prefix+'owner_b'])
            check(0<=min(a,b)<=max(a,b)<len(parents) and int(r[prefix+'both_top'])==(a==b==k)
                  and r[prefix+'valid'] in ('0','1') and all(isfinite(float(r[prefix+f])) for f in
                  ('u','v','distance','code_gap','angle','decoded','margin_a','margin_b','error_a','error_b')),
                  (prefix,i,j))
            if r[prefix+'valid']=='1':
                check(float(r[prefix+'code_gap'])<1.e-10 and float(r[prefix+'decoded'])<1.e-8
                      and float(r[prefix+'distance'])>1.e-5 and float(r[prefix+'angle'])>1.e-4
                      and min(float(r[prefix+'margin_a']),float(r[prefix+'margin_b']))>0
                      and all(1.e-6<float(r[prefix+c])<1-1.e-6 for c in 'uv'),(prefix,i,j))
        valid = (r['dense_valid']==r['restart_valid']=='1' and
                 all(abs(float(r['dense_'+c])-float(r['restart_'+c]))<1.e-5 for c in 'uv'))
        top = valid and r['dense_both_top']==r['restart_both_top']=='1'
        check(int(r['confirmed'])==valid and int(r['confirmed_top'])==top,(i,j))
    for label,count,metric in [('candidate','hermite','distance'),('top','top','top_distance')]:
        group = [r for r in batch if label=='candidate' or r['both_top']=='1']
        worst = max((float(r['distance']) for r in group),default=0.)
        check(worst==float(row[metric]) and len(group)>=min(2,int(row[count])),metric)
        for r in batch:
            r['worst_'+label] = int(r in group and float(r['distance'])==worst)
    for field,number in [('confirmed','ode_confirmed'),('confirmed_top','ode_top')]:
        ok = [r for r in batch if int(r[field])]
        check(len(ok)==int(row[number]),number)
        row[number+'_max'] = max((float(r['restart_distance']) for r in ok),default=None)


def seams(row,batch,parents):
    unique(batch,('path','index'))
    worst = sorted(batch,key=lambda v:-float(v['both']))
    check(len(batch)==min(3,int(row['switches'])) and
          (not batch or float(worst[0]['both'])==float(row['both_max'])) and
          sum(float(r['both'])>.05 for r in batch)==min(len(batch),int(row['fail'])),'worst handoffs')
    for rank,r in enumerate(worst,1):
        a,b = owners(r,parents)
        check(a!=b and 0<=int(r['path'])<10 and 0<=int(r['index'])<1999 and
              0<=float(r['both'])<float('inf') and r['inside'] in ('0','1')
              and int(r['safe'])==(r['inside']=='1' and float(r['both'])<=.05),'handoff')
        r['rank'] = rank


def jet_models(root,models):
    folder = root/'slopeJPair'
    if not folder.exists():
        return {}
    check({p.name for p in folder.glob('*_all') if p.is_dir()}=={s+'_all' for s in models},folder)
    return {stem:comparison(ref['data_seed']) for stem,(ref,*_) in models.items()}


def jet_weight(root,ref,arm):
    path = root/'slopeJet'/(ref['stem']+'_'+arm)/'training.csv'
    check(path.is_file(),path)
    fit = rows(path)
    anchor = [r for r in rows(HERE/'results/span_transfer_repairs.csv') if r['stem']==ref['stem']]
    identity = ('name','stem','seed','data_seed','phase','trial','observations')
    check(fit and all(key(r,identity)==key(ref,identity) and r['update']==arm for r in fit)
          and len({r['weight'] for r in fit})==1 and
          sorted((r['expert'],r['points']) for r in fit)==sorted((r['expert'],r['points']) for r in anchor),path)
    return fit[0]['weight']


def read_group(path,arms):
    data = unique(rows(path/'summary.csv'),('update',))
    check(set(data)==set(product(arms)),path)
    batches = defaultdict(list)
    for tag in ('contacts','seams','replay'):
        file = path/(tag+'.csv')
        if tag=='contacts' and not file.exists() and all(not int(r['roots']) for r in data.values()):
            continue
        for r in rows(file):
            arm = r['update']
            check(arm in arms and key(r,META)==key(data[arm,],META),file)
            batches[arm,tag].append(r)
    return data,batches


def collect(root,dest):
    archive,_,_ = flow_references()
    controls = [r for r in rows(HERE/'results/span_ablation.csv')
                if r['test_seed']==TEST and r['phase']=='diffusion']
    refs = unique(controls,('stem','update'))
    native = unique([r for r in rows(HERE/'results/span_transfer.csv')
                     if r['test_seed']==TEST and r['phase']=='diffusion'],('stem','update'))
    models = {k:v for k,v in archive.items() if v[0]['phase']=='diffusion'}
    check(len(models)==9 and set(refs)==set(product(models,ARMS[:4])) and
          set(native)==set(product(models,('base','head','anchor'))),'451195 controls')
    sites = cohorts()
    extra = jet_models(root,models)
    output = dict(pair=[],pair_replay=[],pair_contacts=[],pair_seams=[])
    for stem,(ref,parents,_,known) in models.items():
        data,batches = read_group(root/'slopePair'/(stem+'_all'),ARMS)
        weights = known.copy()
        for update in UPDATES:
            file = root/'slopeFit'/(stem+'_'+update)/'training.csv'
            if file.exists():
                fit = rows(file)
                check(all(r['stem']==stem and r['update']==update and
                          r['observations']==ref['observations'] for r in fit),file)
                weights[update], = {r['weight'] for r in fit}
        updates = extra.get(stem,())
        if updates:
            jets,examples = read_group(root/'slopeJPair'/(stem+'_all'),updates)
            weights.update({arm:jet_weight(root,ref,arm) for arm in updates})
            data.update(jets)
            batches.update(examples)
        # A replay site must match across all arms, including the derivative controls.
        cache = {}
        for arm in ARMS+updates:
            r = data[arm,]
            check(all(r[k]==ref[k] for k in ('name','stem','phase','data_seed','seed','trial','k'))
                  and r['test_seed']==TEST and r['tracks']==refs[stem,'base']['trajectory']
                  and len(r['weight'])==64 and len(bytes.fromhex(r['weight']))==32
                  and r['weight']==weights.get(arm,r['weight']),(stem,arm))
            summary(r,parents,refs.get((stem,arm)))
            if (stem,arm) in native:
                old = native[stem,arm]
                check(all(r[k]==old[k] for k in ('n','k','edges','weight','unavailable'))
                      and old['tracks']=='10' and r['points']==old['after_points']
                      and r['all_fail']==old['all_after_fail'],(stem,arm))
            replay(r,batches[arm,'replay'],sites[r['data_seed'],r['seed']],parents,cache)
            contacts(r,batches[arm,'contacts'],parents)
            seams(r,batches[arm,'seams'],parents)
            output['pair'].append(r)
            for tag in ('replay','contacts','seams'):
                output['pair_'+tag].extend(batches[arm,tag])
    check((len(output['pair']),len(output['pair_replay']))==((81,557) if extra else (63,427)),
          'missing models or witnesses')
    for name,batch in output.items():
        table(dest/f'slope_{name}.csv',batch)
    return output
