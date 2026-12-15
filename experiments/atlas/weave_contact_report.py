"""Paired held-out Lorenz contact audit. No model or GPU dependencies."""
from collections import defaultdict
from hashlib import sha256
from math import isclose
from struct import pack

from report import HERE,rows
from slope_pair_report import contacts,key,seams,summary,unique


POLICIES = ('metric','gain','tilt','relative','graph','wide','full')
PLAN = ('name','stem','data_seed','seed','phase','trial')
PARAM = ('beta','alpha','multiplier')
META = PLAN+('test_seed','tracks','observations','weight','radius','policy','theta')+PARAM
HARD = ('bad','switches','fail','parent_switches','child_switches','parent_fail',
        'child_fail','all_fail','both_ok','both_max')
DOMAIN = ('covered','overlap','double_ok','points','inside','safe','segments','pairs','chords')


def check(ok,where):
    if not ok:
        raise ValueError(f'Unpaired WEAVE contact audit: {where}')


def archive():
    training = unique([r for r in rows(HERE/'results/echo_merge_branches.csv')
                       if r['name']=='lorenz'],('stem',))
    fixed = unique([r for r in rows(HERE/'results/slope_flow.csv')
                    if (r['update'],r['test_seed'],r['grid'])==('firm','451196','1')],('stem',))
    check(training.keys()==fixed.keys() and len(fixed)==18,'Lorenz reference cohort')
    return {stem:(training[stem,],v) for (stem,),v in fixed.items()}


def solver(r,prefix):
    """The transverse-angle cutoff is stricter than the Newton determinant cutoff."""
    def val(name):
        return float(r[prefix+'_'+name])
    d,y,a,b = map(val,('distance','decoded','error_a','error_b'))
    check(min(d,y,a,b,val('code_gap'),val('angle'))>=0 and val('angle')<=1.+1.e-10 and
          2*max(d,y,a,b)<=d+y+a+b+1.e-10,prefix+' distances')
    for side in 'ab':
        margin = val('margin_'+side)
        check(margin<=.5 and (r[prefix+'_owner_'+side]!=r['expert'] or margin==.5),prefix+' owner')
    valid = (d>1.e-5 and y<1.e-8 and val('code_gap')<1.e-10 and val('angle')>1.e-4 and
             min(val('margin_a'),val('margin_b'))>0 and all(1.e-6<val(c)<1-1.e-6 for c in 'uv'))
    check(int(r[prefix+'_valid'])==valid,prefix+' validity')


def roots(row,batch,parents):
    # The shared audit also checks brackets, Hermite maxima, both owners,
    # and the agreement of the two ODE roots. Keep the original summary fields.
    copy = row.copy()
    contacts(copy,batch,parents)
    # Siblings can hit the same pair. Check both selected tails after deduplication.
    for prefix,count in [('', 'hermite'),('top_', 'top')]:
        selected = {}
        for r in batch:
            if not prefix or r['both_top']=='1':
                idx = key(r,('parent','first','second'))
                selected[idx] = max(selected.get(idx,0.),float(r['distance']))
        high = sorted(selected.values(),reverse=True)[:2]
        check(len(high)==min(2,int(row[count])) and len(selected)<=int(row[count]),count)
        for q in (5,10):
            check(sum(d>q/100 for d in high)==min(2,int(row[prefix+f'over{q:02d}'])),count)
    for r in batch:
        for prefix in ('dense','restart'):
            solver(r,prefix)
    promote = sum(r['both_top']=='0' and r['confirmed_top']=='1' for r in batch)
    demote = sum(r['both_top']==r['confirmed']=='1' and r['confirmed_top']=='0' for r in batch)
    check((promote,demote)==(int(row['ode_promoted']),int(row['ode_demoted'])),'owner changes')
    for flag,f in [('confirmed','ode_confirmed'),('confirmed_top','ode_top')]:
        group = [r for r in batch if r[flag]=='1']
        high = copy[f+'_max']
        check(high==(float(row[f+'_max']) if row[f+'_max'] else None),f+' maximum')
        for r in batch:
            check(int(r['worst_'+flag])==(r[flag]=='1' and float(r['restart_distance'])==high),flag)
        for q in (5,10):
            check(int(row[f+f'_over{q:02d}'])==sum(float(r['restart_distance'])>q/100 for r in group),f)
        forced = sum(all(float(r[p+'_distance'])-float(r[p+'_decoded'])>.10
                         for p in ('dense','restart')) for r in group)
        check(int(row[f+'_forced'])==forced,f+' triangle bound')


def policy_checks(data):
    check(set(data)=={(p,) for p in POLICIES},'gate cohort')
    for (label,),r in data.items():
        beta,alpha,mult = map(float,key(r,PARAM))
        check(1<=beta<float('inf') and 0<=alpha<float('inf') and 0<mult<=1 and
              r['theta']==sha256(pack('<3d',beta,alpha,mult)).hexdigest(),label)
        if label not in ('wide','full'):
            check(mult==1.,label)
        if label in ('metric','gain','tilt'):
            check(alpha==0. and (label!='metric' or beta==1.),label)
    # Widening only rescales the scores. It cannot move the winning expert
    # or remove a candidate, although it can reveal additional brackets.
    for narrow,wide in [('relative','wide'),('graph','full')]:
        a,b = data[narrow,],data[wide,]
        check(key(a,HARD+PARAM[:2])==key(b,HARD+PARAM[:2]) and
              all(int(a[k])<=int(b[k]) for k in DOMAIN),wide)


def collect(src):
    models = archive()
    folder = src/'weaveContact'
    check({p.name for p in folder.iterdir() if p.is_dir()}==set(models),folder)
    output = dict(contact=[],roots=[],seams=[])
    tracks = {}
    for stem,(train,ref) in models.items():
        path = folder/stem
        parents = list(map(int,ref['parents'].split()))
        data = unique(rows(path/'summary.csv'),('policy',))
        policy_checks(data)
        cases = defaultdict(list)
        for name,label in [('contacts','roots'),('seams','seams')]:
            file = path/(name+'.csv')
            if file.is_file():
                for r in rows(file):
                    policy = r['policy']
                    check((policy,) in data and key(r,META)==key(data[policy,],META),file)
                    cases[policy,label].append(r)
        study = src/'weaveStudy'/stem/'summary.csv'
        other = unique(rows(study),('policy',)) if study.is_file() else None
        check(other is None or other.keys()==data.keys(),study)
        for policy in POLICIES:
            r = data[policy,]
            loc = stem,policy
            check(key(r,PLAN)==key(train,PLAN)==key(ref,PLAN) and r['test_seed']=='451198'
                  and r['observations']==train['observations'] and r['weight']==ref['weight']
                  and isclose(float(r['radius']),float(train['radius']),rel_tol=1.e-10)
                  and r['unavailable']==data['metric',]['unavailable']
                  and len(r['tracks'])==64 and len(bytes.fromhex(r['tracks']))==32
                  and tracks.setdefault(r['data_seed'],r['tracks'])==r['tracks']!=ref['trajectory'],loc)
            summary(dict(r,update=policy),parents)
            check(int(r['all_fail'])<=int(r['fail'])+2*int(r['bad']) and
                  int(r['edges'])-int(r['switches'])+2*int(r['inside'])<=int(r['segments'])<=int(r['points'])
                  and bool(int(r['switches']))==bool(r['both_max']) and
                  (int(r['roots'])>0)==(int(r['hermite'])>0),loc)
            if other is not None:
                v = other[policy,]
                cols = PLAN+PARAM+('weight','observations','test_seed','n','edges','k','unavailable')
                check(key(r,cols)==key(v,cols) and r['all_fail']==v['all_after_fail'] and
                      isclose(float(r['both_max'] or 0.),float(v['after_worst']),abs_tol=1.e-10) and
                      all(r[c]==v['after_'+c] for c in ('points','covered','overlap','double_ok',
                                                        'bad','switches','inside','fail')),loc)
            roots(r,cases[policy,'roots'],parents)
            seams(r,cases[policy,'seams'],parents)
            output['contact'].append(r)
            for label in ('roots','seams'):
                output[label].extend(cases[policy,label])
    check(len(set(tracks.values()))==3,'three training projections')
    return output
