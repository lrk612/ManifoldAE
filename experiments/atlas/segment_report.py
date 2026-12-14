"""Collect complete paired comparisons. No checkpoint or trajectory access."""
import argparse
import math
from pathlib import Path

from report import HERE,NAMES,rows,table


CASES = {'ks':4,'ksd':4,'l8':8,'l23':23}
KS = ('standard','bursts','val_bursts')
LORENZ = ('20270822','20270829')
FRESH = ('20270905','20270912')
TAGS = ('base','one','span','seam','static','joint')
SELECTED = ('base','selected','normal','guard')
COUNTS = ('n top inside owned removed added both inaccurate never live_never '
          'top_added top_removed').split()


def require(ok,message):
    if not ok:
        raise ValueError(message)


def indexed(items,keys,expected):
    index = {tuple(row[k] for k in keys):row for row in items}
    require(len(index)==len(items) and set(index)==set(expected),f'Unexpected {keys} grid.')
    return index


def read(root,job,case,key):
    return rows(root/f'study{job}'/case/f'{key}.csv')


def counts(records,tag):
    data = [r for r in records if r['tag']==tag]
    out = {k:sum(int(r[k]) for r in data) for k in COUNTS}
    for main,top,drop,add in [('n','inside','removed','added'),('top','owned','top_removed','top_added')]:
        require(out[main]-out[drop]+out[add]==out[top],f'Inconsistent crossing counts for {tag}.')
    require(out['both']<=out['removed'] and out['owned']<=out['inside'],'Invalid root ownership.')
    return out


def same(a,b,fields):
    for k in fields:
        if a[k]!=b[k]:
            require(math.isclose(float(a[k]),float(b[k]),abs_tol=1.e-7,rel_tol=1.e-7),f'Inconsistent {k}.')


def sequence(root,case,paths,tags,metrics,domain):
    grid = [(s,t) for s in paths for t in tags]
    scores = indexed(read(root,metrics,case,'scores'),('split','tag'),grid)
    graphs = indexed(read(root,domain,case,'components'),('split','tag'),grid)
    replay = indexed(read(root,metrics,case,'replay'),('split','tag','part'),
                     [(s,t,p) for s,t in grid for p in ('tie','shared')])
    roots = read(root,domain,case,'roots')
    require(all((r['split'],r['tag']) in grid for r in roots),'Unexpected root record.')
    require(len({(r['split'],r['tag'],r['expert']) for r in roots})==len(roots),'Duplicate expert.')
    for split,tag in grid:
        r,g = scores[split,tag],graphs[split,tag]
        b = scores[split,'base']
        require(int(r['K'])==CASES[case] and int(r['d'])==2,'Unexpected chart dimension.')
        require(all(math.isfinite(float(r[k])) and 0<=float(r[k])<1.e-5
                    for k in ('soft_check','noisy_check')),'Soft mixture mismatch.')
        require(int(r['switches'])==int(g['switches'])==int(r['tie'])//2+int(r['interrupted'])
                and int(r['support'])==int(g['support_points']),'Graph/score mismatch.')
        for p in ('tie','shared'):
            q = replay[split,tag,p]
            require(int(q['n'])==int(b[p]) and int(q['before'])==int(b[p])-int(b[p+'_fail']),
                    'Fixed controls do not match the original switch or overlap set.')
            require(int(q['after'])==int(q['before'])+int(q['gained'])-int(q['lost_domain'])
                    -int(q['lost_landing']) and int(q['after'])<=int(q['kept'])<=int(q['n']),
                    'Inconsistent overlap replay.')
        orig = [v for v in roots if v['split']==split]
        values = counts(orig,tag)
        same(values,counts(orig,'base'),('n','top','never'))
        yield r,g,dict(split=split,tag=tag,**values),[replay[split,tag,k] for k in ('tie','shared')]


def collect(root,dest):
    dest.mkdir(exist_ok=True,parents=True)
    result = {}
    def save(key,case,row):
        result.setdefault(key,[]).append(dict(case=case,**row))
    for case,K in CASES.items():
        held = KS if case.startswith('k') else LORENZ
        for job,splits in [('LE',('train',)),('LF',held),('LP',() if case.startswith('k') else FRESH)]:
            if not splits:
                continue
            data = read(root,job,case,'mined')
            indexed(data,('split','expert'),[(s,str(i)) for s in splits for i in range(K)])
            for s in splits:
                sub = [r for r in data if r['split']==s]
                require(all(int(r['parts'])==8 for r in sub),'Unexpected search resolution.')
                totals = {k:sum(int(r[k]) for r in sub) for k in ('starts','roots')}
                if job=='LE':
                    training = totals['roots']
                save('mined',case,dict(split=s,**totals))
        route = read(root,'LG',case,'route')
        indexed(route,('tag',),[('one',),('span',)])
        for r in route:
            require(0<=int(r['kernels'])<=int(r['targets'])<=int(r['roots'])==training,
                    'Unexpected training target count.')
            save('route',case,r)
        choices = read(root,'LO',case,'selection')
        indexed(choices,('tag',),[('base',),('one',),('span',)])
        source = min(choices,key=lambda r:int(r['cost']))['tag']
        for r in choices:
            cost = sum(int(r[k]) for k in ('inside','tie_fail','shared_fail','unresolved'))
            require(cost==int(r['cost']) and 2*int(r['switches'])==int(r['tie'])+int(r['unresolved']),
                    'Inconsistent training risk.')
            save('selection',case,dict(**r,chosen=int(r['tag']==source)))
        for job,tags in [('LI',TAGS[3:]),('LO',SELECTED[1:])]:
            fits = read(root,job,case,'fit')
            indexed(fits,('tag',),[(t,) for t in tags])
            for r in fits:
                if job=='LO':
                    require(r['source']==source,'Selection is not train-only minimum.')
                save('fit',case,r)
        reference = {}
        for periods,tags,m,d in [(held,TAGS,'LJ','LK'),(held,SELECTED,'LQ','LR'),
                                  (() if case.startswith('k') else FRESH,SELECTED,'LS','LT')]:
            if not periods:
                continue
            for s,g,a,replay in sequence(root,case,periods,tags,m,d):
                key = (s['split'],s['tag'])
                record = [s,g,a,*replay]
                if key in reference:
                    for v,w in zip(record,reference[key]):
                        same(v,w,v.keys())
                    continue
                if s['tag']=='selected' and periods==held and source in ('base','span'):
                    tag = 'seam' if source=='base' else 'joint'
                    for v,w in zip(record,reference[s['split'],tag]):
                        same(v,w,set(v)-{'tag'})
                reference[key] = record
                for item,row in zip(('scores','components','roots','replay','replay'),record):
                    save(item,case,row)
        contact = read(root,'LX',case,'contact')
        periods = held if case.startswith('k') else held+FRESH
        indexed(contact,('split','tag'),[(s,t) for s in periods for t in ('base','selected','normal')])
        for row in contact:
            s = reference[row['split'],row['tag']][0]
            require(int(row['parts'])==8 and int(s['switches'])==int(row['switches'])
                    and int(row['brackets'])==int(row['valid'])+int(row['interrupted'])
                    and int(row['brackets'])>=int(row['switches'])+int(row['hidden'])
                    and float(row['eq_error'])<=1.e-8,'Inconsistent dense contact survey.')
            save('contact',case,row)
        samples = {}
        for seed in range(9501,9505):
            for job,tags in [(('LL' if seed<9503 else 'LM'),TAGS),
                             (('LU' if seed<9503 else 'LV'),SELECTED)]:
                data = read(root,job,case,str(seed))
                indexed(data,('tag',),[(t,) for t in tags])
                for r in data:
                    require(int(r['seed'])==seed and int(r['K'])==K,'Invalid sampling control.')
                    key = seed,r['tag']
                    if key in samples:
                        same(r,samples[key],('soft_w1','hard_w1'))
                        continue
                    samples[key] = r
                    save('samples',case,r)
    for name in NAMES:
        for seed in (1,4,5):
            ref = None
            for job,tags in [('LN',('base','static','seam')),('LW',('base','normal'))]:
                folder = f'{seed}/{name}'
                data = read(root,job,folder,'metrics')
                indexed(data,('tag',),[(t,) for t in tags])
                fit = read(root,job,folder,'strength')
                indexed(fit,('tag',),[(t,) for t in tags[1:]])
                for r in fit:
                    require(not int(r['ties']),'Time ordering leaked into mesh training.')
                    save('mesh_fit',name,dict(seed=seed,**r))
                for r in data:
                    require(r['name']==name and int(r['seed'])==seed and int(r['n'])==4096
                            and int(r['d'])==(1 if name=='circle' else 2),'Unexpected mesh configuration.')
                    require(max(float(r[k]) for k in ('soft_check','noisy_check'))<1.e-5,
                            'Mesh prediction mismatch.')
                    if r['tag']=='base':
                        if ref is not None:
                            same(r,ref,r.keys())
                            continue
                        ref = r
                    save('mesh',name,r)
    for key,data in result.items():
        table(dest/f'segment_{key}.csv',data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
