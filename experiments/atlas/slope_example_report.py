"""Audit all experts on the very same ODE-confirmed firm collision points."""
from itertools import product
from math import hypot,isfinite

from report import rows,table
from slope_pair_report import key,unique


ARMS = ('base','anchor','firm')
SITE = ('stem','expert','first','second')
META = SITE+('data_seed','seed','trial','test_seed')
IDENTITY = META+('update','point','weight')


def check(ok,where):
    if not ok:
        raise ValueError(f'Unpaired Lorenz example: {where}')


def audit_errors(row,batch):
    """Recompute both distinct-assignment optima without the tensor implementation."""
    n = int(row['k'])
    charts = sorted(batch,key=lambda v:int(v['chart']))
    check([int(v['chart']) for v in charts]==list(range(n)) and
          all(key(v,IDENTITY)==key(row,IDENTITY) for v in charts),'expert list')
    active,errors = [],[]
    for name,side in zip(('left','right'),'ab'):
        gaps = [float(v['gap_'+side]) for v in charts]
        err = [float(v['err_'+side]) for v in charts]
        owner = int(row[name])
        check(all(isfinite(x) and x>=0 for x in gaps+err) and min(gaps)==0 and
              gaps.index(0.)==owner and err[owner]==float(row['error_'+side]),name)
        active.append([g<.5 for g in gaps])
        errors.append(err)
    k = int(row['expert'])
    check(0<=k<n and int(row['shared'])==all(a[k] for a in active),'shared chart')
    for field,left,right in [('best','i','j'),('restricted','m','n')]:
        choices = ((max(errors[0][i],errors[1][j]),i,j) for i,j in product(range(n),repeat=2)
                   if i!=j and (field=='best' or (active[0][i] and active[1][j])))
        value = None if row[field]=='' else float(row[field])
        check((value,int(row[left]),int(row[right]))==min(choices,default=(None,-1,-1)),field)


def audit_lines(row,batch):
    """At the center, the physical plane preserves the chord but only projects errors."""
    index = unique(batch,('branch','index'))
    check(set(index)==set(product('01',map(str,range(51)))),'curve grid')
    for (branch,i),v in index.items():
        check(key(v,IDENTITY)==key(row,IDENTITY) and float(v['offset'])==(int(i)-25)/100
              and 0<=int(v['owner'])<int(row['k']) and v['in_band'] in ('0','1')
              and (v['owner']!=row['expert'] or v['in_band']=='1')
              and all(isfinite(float(v[k])) for k in ('x1','x2','y1','y2','z1','z2')),i)
    a,b = index['0','25'],index['1','25']
    for v,sign,side in [(a,-1,'a'),(b,1,'b')]:
        check(v['owner']==row['expert'] and abs(float(v['x2']))<1.e-10 and
              abs(float(v['x1'])-.5*sign*float(row['distance']))<1.e-10 and
              hypot(*(float(v['x'+j])-float(v['y'+j]) for j in '12'))
              <=float(row['error_'+side])+1.e-10,'center '+side)
    def gap(field):
        return hypot(*(float(a[field+j])-float(b[field+j]) for j in '12'))
    check(abs(gap('z')-float(row['gap']))<1.e-10 and gap('y')<1.e-8,'center codes')


def collect(root,dest,pairs):
    models = unique([r for r in pairs['pair'] if r['update'] in ARMS],('stem','update'))
    contacts = unique([r for r in pairs['pair_contacts'] if r['update']=='firm'
                       and r['confirmed_top']=='1'],SITE)
    stems = sorted({loc[0] for loc in contacts})
    check(len(stems)==9 and set(models)==set(product(stems,ARMS)),'model cohort')
    out = dict(examples=[],lines=[],alternatives=[])
    for stem in stems:
        folder = root/'slopeExample'/stem
        cases = [loc for loc in contacts if loc[0]==stem]
        group = unique(rows(folder/'summary.csv'),SITE+('update',))
        check(len(cases)==2 and set(group)=={(*loc,arm) for loc in cases for arm in ARMS},stem)
        batches = {}
        for label,arms in [('lines',('firm',)),('errors',ARMS)]:
            for v in rows(folder/(label+'.csv')):
                loc = key(v,SITE+('update',))
                check(loc in group and v['update'] in arms,label)
                batches.setdefault((label,loc),[]).append(v)
        for case in cases:
            ref = contacts[case]
            firm = group[case+('firm',)]
            check(len(firm['point'])==64 and len(bytes.fromhex(firm['point']))==32 and
                  firm['weight']==ref['weight'] and firm['left']==firm['right']==ref['expert']
                  and float(firm['gap'])<1.e-10 and
                  abs(float(firm['gap'])-float(ref['restart_code_gap']))<1.e-10 and
                  all(abs(float(firm[f])-float(ref['restart_'+f]))<1.e-7
                  for f in ('distance','error_a','error_b')),case)
            # The two inverse updates share exactly the same coordinate heads.
            check(group[case+('anchor',)]['gap']==firm['gap'],'anchor coordinates')
            for arm in ARMS:
                loc = case+(arm,)
                r = group[loc]
                model = models[stem,arm]
                check(key(r,META)==key(ref,META) and key(r,('k','weight'))==key(model,('k','weight'))
                      and r['point']==firm['point'] and r['distance']==firm['distance']
                      and 0<=float(r['gap'])<float('inf'),loc)
                errors = batches.get(('errors',loc),[])
                audit_errors(r,errors)
                out['examples'].append(r)
                out['alternatives'].extend(errors)
                if arm=='firm':
                    lines = batches.get(('lines',loc),[])
                    audit_lines(r,lines)
                    out['lines'].extend(lines)
    for label,batch in out.items():
        table(dest/f'slope_{label}.csv',batch)
    return out
