"""Pair fixed prior switch events with the two archived 16x SPAN controls."""
from itertools import product
from math import isclose,isfinite

from report import HERE,rows,table
from span_flow_report import METRICS


ARMS = ('base','head','decoder','anchor','local','retain','guard')
SIDES = ('all','0','1','2')
SITE = ('id','path','lo16','hi16','frame','src','dst','third','speed')
META = ('name','data_seed','seed','phase','trial','test_seed','stem','observations','arm','grid')
COUNTS = ('valid','interrupted','switches','tie_fail','rescued','damaged','anchor_rescued',
          'anchor_damaged','anchor_velocity_gap_worse',*(f+'_worse' for f in METRICS))


def check(ok,where):
    if not ok:
        raise ValueError(f'Unpaired fixed root: {where}')


def close(a,b):
    return isclose(float(a),float(b),rel_tol=1.e-10,abs_tol=1.e-10)


def group(batch,keys,expected):
    result = {tuple(r[k] for k in keys):r for r in batch}
    check(len(result)==len(batch) and set(result)==set(expected),('missing/duplicate',keys))
    return result


def references():
    selected = [r for r in rows(HERE/'results/span_transfer_heads.csv') if r['phase']=='diffusion']
    stems = {r['stem'] for r in selected}
    check(len(stems)==9,'models')
    def read(part):
        return [r for r in rows(HERE/f'results/span_{part}.csv') if r['grid']=='16' and r['arm']=='prior']
    summary,events = {},{}
    # SPAN archived all four maxima but printed detailed cases only for three.
    detailed = tuple(f for f in METRICS if f!='velocity_error')
    for update,part in [('base','flow'),('anchor','apply')]:
        summary[update] = group(read(part),('stem',),product(stems))
        events[update] = group(read(part+'_cases'),('stem','criterion'),product(stems,detailed))
    for stem in sorted(stems):
        ref = {k:summary[k][stem,] for k in summary}
        heads = [r for r in selected if r['stem']==stem]
        check(sorted(int(r['expert']) for r in heads)==list(range(int(ref['base']['k']))),stem)
        active = {r['expert'] for r in heads if int(r['rounds'])}
        worst = {(k,f):events[k][stem,f] for k,f in product(events,detailed)}
        yield stem,(ref,active,worst)


def audit(summary,cases,ref,active,worst,arms=ARMS):
    data = group(summary,('update','sides'),product(arms,SIDES))
    index = group(cases,('update','sides','criterion'),
                  ((u,s,f) for (u,s),r in data.items() if int(r['valid']) for f in METRICS))
    old = ref['base']
    roots = summary[0]['roots']
    expected = {f:old[f] for f in (*META,'k')}
    expected.update(roots=roots,active=str(len(active)))
    check(len(roots)==64 and all(r[f]==v for r in [*summary,*cases] for f,v in expected.items()),old['stem'])
    for u,row in ref.items():
        actual = data[u,'all']
        check(all(actual[f]==row[f] for f in (*META,'k','valid','interrupted','switches','tie_fail')),u)
        for f in METRICS:
            case = index[u,'all',f]
            check(case['id']==row[f+'_id'] and
                  all(close(actual[f+t],row[f+t]) for t in ('_max','_p95')),(u,f))
            if f!='velocity_error':
                saved = worst[u,f]
                check(all(case[k]==saved[k] for k in SITE) and
                      all(close(case[k],saved[k]) for k in (*METRICS,'left','right')),(u,f))
    sites,values = {},{}
    for (u,s),r in data.items():
        n,failed = int(r['valid']),int(r['tie_fail'])
        check(n+int(r['interrupted'])==int(r['switches']) and int(r['interrupted'])>=0 and
              all(0<=int(r[k])<=n for k in COUNTS if k not in ('switches','interrupted')) and
              all(r[k]==data['base',s][k] for k in ('valid','interrupted','switches')),(u,s))
        if s=='all':
            check(all(int(r[k])==sum(int(data[u,t][k]) for t in SIDES[1:]) for k in COUNTS),u)
        for label,arm in [('', 'base'),('anchor_','anchor')]:
            a,b = int(r[label+'rescued']),int(r[label+'damaged'])
            m = int(data[arm,s]['tie_fail'])
            check(a<=m and b<=n-m and m-a+b==failed and (u!=arm or a+b==0),(u,s,arm))
        if u=='anchor':
            check(not int(r['anchor_velocity_gap_worse']) and r['rescued']==data['base',s]['anchor_damaged']
                  and r['damaged']==data['base',s]['anchor_rescued'],s)
        for f in METRICS:
            if not n:
                check(not any(r.get(f+t) for t in ('_max','_p95','_id')),(u,s,f))
                continue
            peak = float(r[f+'_max'])
            case = index[u,s,f]
            check(0<=float(r[f+'_p95'])<=peak<float('inf') and case['id']==r[f+'_id']
                  and close(peak,case[f]) and peak<=float(data[u,'all'][f+'_max']),(u,s,f))
            if f=='tie_side':
                check((peak>.05)==(failed>0),(u,s,f))
            if u=='base' or s=='0':
                check(not int(r[f+'_worse']) and all(close(r[f+t],data['base',s][f+t])
                      for t in ('_max','_p95')),(u,s,f))
            i,j = case['src'],case['dst']
            sides = str(int(i in active)+int(j in active))
            ident = tuple(case[k] for k in SITE)
            check(s in ('all',sides) and i!=j and all(0<=int(a)<int(old['k']) for a in (i,j))
                  and int(case['src_active'])==int(i in active) and int(case['dst_active'])==int(j in active)
                  and sites.setdefault(case['id'],ident)==ident and case['third']=='-1'
                  and 0<=int(case['path'])<10 and 0<=int(case['lo16'])==int(case['hi16'])-1<1999*16
                  and int(case['lo16'])<=float(case['frame'])*16<=int(case['hi16'])
                  and 0<float(case['speed'])<float('inf'),(u,s,f,'site'))
            check(index[u,sides,f]['id']==case['id'],(u,s,f,'stratum'))
            for k in (*METRICS,'left','right'):
                v = float(case[k])
                check(isfinite(v) and v>=0 and values.setdefault((u,case['id'],k),v)==v,(u,s,f,k))
            for arm in ('base','anchor'):
                v = float(case[arm])
                check(0<=v<=float(data[arm,sides][f+'_max']) and
                      values.setdefault((arm,case['id'],f),v)==v,(u,s,f,arm))
            a,b = map(float,(case['left'],case['right']))
            check(max(a,b)==float(case['tie_side']) and abs(a-b)-1.e-10<=float(case['tie_gap'])<=a+b+1.e-10
                  and float(case['velocity_gap'])<=2*float(case['velocity_error'])+1.e-10,(u,s,f,'metrics'))


def collect(root,dest):
    from slope_run import comparison
    folder = root/'slopeFixed'
    refs = dict(references())
    check({p.parent.name for p in folder.glob('*/*.csv')}==set(refs),'fixed runs')
    fixed,events = [],[]
    for stem,reference in refs.items():
        summary,cases = [rows(folder/stem/(part+'.csv')) for part in ('summary','cases')]
        audit(summary,cases,*reference)
        fixed.extend(summary)
        events.extend(cases)
        if (root/'slopeJFixed').exists():
            arms = comparison(summary[0]['data_seed'])
            pilot = root/'slopeJFixed'/stem
            extra,peaks = [rows(pilot/(k+'.csv')) for k in ('summary','cases')]
            audit(extra,peaks,*reference,arms=('base','anchor',*arms))
            for previous,new,output in ((summary,extra,fixed),(cases,peaks,events)):
                def controls(batch):
                    return [r for r in batch if r['update'] in ('base','anchor')]
                check(controls(previous)==controls(new),(stem,'fixed pilot controls'))
                check(all(r['roots']==summary[0]['roots'] for r in new),(stem,'fixed pilot roots'))
                output.extend(r for r in new if r['update'] in arms)
    table(dest/'slope_fixed.csv',fixed)
    table(dest/'slope_fixed_cases.csv',events)
    return dict(fixed=fixed,fixed_cases=events)
