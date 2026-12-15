"""Check the held-out Lorenz trajectory audit and its independent root replay."""
from itertools import product
from math import inf,isclose
import re

from report import HERE,rows
from slope_flow_report import FIELDS,GRIDS,validate
from slope_gate_report import MODEL
from slope_pair_report import key,unique
from weave_fit import POLICIES
from weave_roots import PAIRS,TEST


THETA = ('beta','alpha','multiplier')
CONFIG = MODEL+('test_seed','trajectory','states','radius','k','parents')
META = CONFIG+THETA+('policy','grid','root_hash')
BAND = ('points','covered','overlap','double_ok','inside')
EVENT = ('id','path','lo16','hi16','src','dst','parent_src','parent_dst','third')
VALUES = ('frame','speed','left','right')+FIELDS


def check(ok,where):
    if not ok:
        raise ValueError(f'Inconsistent WEAVE Lorenz flow: {where}')


def archive():
    def read(tag):
        return rows(HERE/'results'/(tag+'.csv'))
    trained = unique([r for r in read('echo_merge_branches') if r['name']=='lorenz'],('stem',))
    prior = [r for r in read('slope_flow') if r['update']=='firm' and r['grid']=='1']
    fixed = unique([r for r in prior if r['test_seed']=='451196'],('stem',))
    gain = unique([r for r in read('slope_gate') if r['name']=='lorenz' and r['policy']=='gain'],('stem',))
    check(len(trained)==18 and trained.keys()==fixed.keys()==gain.keys(),'archive')
    old = {r[f] for r in prior for f in ('states','trajectory')}|{r['states'] for r in gain.values()}
    return {s:dict(v,radius=trained[s,]['radius'],parents=fixed[s,]['parents'])
            for (s,),v in gain.items()},old


def root_case(v,r,total):
    """The maximum must be a visible physical tie within the reported interval."""
    f = v['criterion']
    loc = r['stem'],r['policy'],r['grid'],f
    i,j,path,a,b = map(int,key(v,('src','dst','path','lo16','hi16')))
    parents = list(map(int,r['parents'].split()))
    check(key(v,META)==key(r,META) and v['id']==r[f+'_id'] and v[f]==r[f+'_max']
          and 0<=int(v['id'])<(total if r['grid']=='16' else int(r['switches'])),loc)
    check(0<=path<10 and 0<=a<b<=16*1999 and a<=float(v['frame'])*16<=b and
          (b-a==1 or (r['grid']=='1' and b-a==16 and a%16==0 and int(r['compound'])>0)),loc)
    check(i!=j and 0<=i<len(parents) and 0<=j<len(parents) and
          int(v['parent_src'])==parents[i] and int(v['parent_dst'])==parents[j] and
          v['third']=='-1' and 0<=float(v['eq_error'])<=1.e-8 and 0<float(v['speed'])<inf,loc)
    x,y = float(v['left']),float(v['right'])
    check(x>=0 and y>=0 and max(x,y)==float(v['tie_side']) and
          abs(x-y)-1.e-10<=float(v['tie_gap'])<=x+y+1.e-10 and
          float(v['velocity_gap'])<=2*float(v['velocity_error'])+1.e-10 and
          all(0<=float(v[g])<=float(r[g+'_max']) for g in FIELDS),loc)


def paired(r,baseline,fine,total):
    validate(dict(r,update=r['policy']),fine)
    loc = r['stem'],r['policy'],r['grid']
    b,a,u = map(float,key(r,THETA))
    check(1<=b<inf and 0<=a<inf and 0<u<=1 and (r['policy'] in ('wide','full') or u==1)
          and (r['policy'] not in ('metric','gain','tilt') or a==0),loc)
    dispatch = THETA+('gate_checked','root_checked','gate_delta','root_delta')
    check(key(r,dispatch)==key(fine,dispatch) and int(r['gate_checked'])==20000+int(fine['n'])
          and int(r['root_checked'])==39*total and
          all(0<=float(r[f])<=1.e-8 for f in ('gate_delta','root_delta')),loc)
    n,c,u,v = map(int,key(r,('n','changed','rescued','damaged')))
    old,new = int(baseline['all_fail']),int(r['all_fail'])
    bad = int(r['bad'])
    check(r['unavailable']==baseline['unavailable'] and 0<=u<=old and 0<=v<=new and
          old-new==u-v and u+v<=2*c and abs(bad-int(baseline['bad']))<=c<=n and
          (r['policy']!='metric' or (c==0 and b==1)),loc)
    check(bad+int(r['covered'])-n<=int(r['overlap']) and new>=bad-10 and
          int(r['inside'])<=int(r['overlap']) and
          (r['root_hash']==fine['root_hash'])==(int(r['missed'])==0),loc)
    # The 1x frames are a literal subset of the 16x grid.
    extra = int(fine['n'])-n
    for f in ('bad','covered','double_ok','overlap','unavailable','changed'):
        check(0<=int(fine[f])-int(r[f])<=extra,(loc,f))
    check(extra<=int(fine['points'])-int(r['points'])<=int(r['k'])*extra,loc)
    # Only a compound 1x interval can remove a coarse root at 16x.
    for f in ('valid','interrupted','tie_fail','parent_switches','child_switches'):
        check(-int(r['compound'])<=int(fine[f])-int(r[f])<=int(r['missed'])+int(r['compound']),(loc,f))


def rescaled(a,b,examples):
    """A positive scaling can widen a band but cannot move the physical boundary."""
    loc = a['stem'],a['policy'],b['policy'],a['grid']
    check(all(int(a[k])<=int(b[k]) for k in BAND),loc)
    # Two nearly equal scores can round to a tie in the last bisection step.
    # Keep the two exact hashes. Independent replay checks every bracket and time.
    numerical = {f+'_'+q for f in FIELDS for q in ('p95','max')}
    varying = {'policy'}
    if float(b['multiplier'])!=1:
        varying.update((*BAND,'soft','root_hash','multiplier','gate_delta','root_delta',*numerical))
    check(all(a[k]==b[k] for k in a if k not in varying) and
          all(isclose(float(a[k]),float(b[k]),rel_tol=1.e-9,abs_tol=1.e-10) for k in numerical),loc)
    for f in FIELDS:
        x,y = [examples[r['policy'],r['grid'],f] for r in (a,b)]
        check(key(x,EVENT)==key(y,EVENT) and all(isclose(float(x[k]),float(y[k]),
              rel_tol=0,abs_tol=1.e-9) for k in VALUES),(loc,f))


def audit(summary,cases,ref):
    stem = ref['stem']
    data = unique(summary,('policy','grid'))
    examples = unique(cases,('policy','grid','criterion'))
    check(set(data)==set(product(POLICIES,GRIDS)) and
          set(examples)==set(product(POLICIES,GRIDS,FIELDS)),stem)
    base = data['metric','1']
    fixed = MODEL+('parents','k')
    check(key(base,fixed)==key(ref,fixed) and base['test_seed']==str(TEST)
          and isclose(float(base['radius']),float(ref['radius']),rel_tol=1.e-10)
          and data['gain','1']['beta']==ref['beta'],stem)
    seen = {}
    for (p,g),r in data.items():
        check(key(r,CONFIG)==key(base,CONFIG) and all(re.fullmatch('[0-9a-f]{64}',r[f])
              for f in ('root_hash','trajectory','states','observations','weight')),(stem,p,g))
        fine = data[p,'16']
        total = int(fine['switches'])+int(data[p,'1']['compound'])
        paired(r,data['metric',g],fine,total)
        for f in FIELDS:
            v = examples[p,g,f]
            root_case(v,r,total)
            site = p,v['id']
            record = key(v,EVENT+VALUES+('eq_error',))
            check(seen.setdefault(site,record)==record,(stem,site))
    for (a,b),g in product(PAIRS,GRIDS):
        rescaled(data[a,g],data[b,g],examples)
    return base


def collect(src):
    refs,old = archive()
    dest = src/'weaveFlow'
    for name in ('summary','cases'):
        check({p.parent.name for p in dest.glob('*/'+name+'.csv')}==set(refs),name)
    result = dict(flow=[],flow_cases=[])
    paths = {}
    for stem,ref in refs.items():
        batch,cases = [rows(dest/stem/f) for f in ('summary.csv','cases.csv')]
        r = audit(batch,cases,ref)
        pair = key(r,('trajectory','states'))
        check(not old.intersection(pair) and paths.setdefault(r['data_seed'],pair)==pair,stem)
        result['flow'].extend(batch)
        result['flow_cases'].extend(cases)
    check(len(paths)==3 and len({v for pair in paths.values() for v in pair})==6,'heldout')
    return result


def replayed(r,a,b):
    loc = r['stem'],r['policy'],r['scaled'],r['grid']
    common = MODEL+('test_seed','trajectory','states','grid')
    check(key(r,common)==key(a,common)==key(b,common) and r['test_seed']==str(TEST)
          and (r['policy'],r['scaled'])==(a['policy'],b['policy']) in PAIRS
          and r['multiplier']==b['multiplier'] and r['root_hash']==a['root_hash']
          and r['scaled_hash']==b['root_hash'] and r['reproduced']==r['scaled_reproduced']=='1',loc)
    check(r['before']==r['after']==r['paired']==a['switches']==b['switches'] and
          all(r[f]=='0' for f in ('missing','extra','id_errors','direction_errors','third_errors')),loc)
    same = a['root_hash']==b['root_hash']
    m,d = int(r['frame_changed']),float(r['frame_max'])
    x,y = float(r['frame']),float(r['other_frame'])
    check(int(r['same_hash'])==int(same) and 0<=m<=int(r['paired']) and
          (float(b['multiplier'])<1 or same) and
          same==(m==0)==(d==0) and abs(x-y)==d<=1.e-9 and float(r['time_max'])==.01*d,loc)
    lo,hi,i,j,t = map(int,key(r,('lo16','hi16','src','dst','third')))
    check(0<=int(r['path'])<10 and 0<=lo<hi<=1999*16 and lo<=16*min(x,y)<=16*max(x,y)<=hi
          and (hi-lo==1 or (r['grid']=='1' and hi-lo==16 and lo%16==0))
          and 0<=int(r['id'])==int(r['other_id']) and 0<=i<int(a['k']) and 0<=j<int(a['k'])
          and i!=j and -1<=t<int(a['k']) and t not in (i,j),loc)


def collect_roots(src):
    refs,_ = archive()
    folder = src/'weaveRoots'
    check({f.parent.name for f in folder.glob('*/roots.csv')}==set(refs),'replay cohort')
    result = []
    for stem in refs:
        data = unique(rows(src/'weaveFlow'/stem/'summary.csv'),('policy','grid'))
        batch = rows(folder/stem/'roots.csv')
        pairs = unique(batch,('policy','scaled','grid'))
        check(set(pairs)=={(*pair,g) for pair,g in product(PAIRS,GRIDS)},stem)
        for (p,q,g),r in pairs.items():
            check(r['stem']==stem and int(r['id'])<int(data[p,g]['switches'])+
                  (int(data[p,'1']['compound']) if g=='16' else 0),stem)
            replayed(r,data[p,g],data[q,g])
        result.extend(batch)
    return {'switches':result}
