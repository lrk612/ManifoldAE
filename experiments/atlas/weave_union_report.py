"""Validate the shared collision screen against the independent policy searches."""
from itertools import product

from report import rows
from slope_gate_report import MODEL,check
from slope_pair_report import key,unique
from weave_fit import POLICIES
from weave_physical import FIELDS,physical
from weave_union import reduce_pairs


def audit(summaries,experts,cases,base):
    index = unique(summaries,('policy','domain'))
    charts = unique(experts,('expert',))
    ref = base['metric']
    stem = ref['stem']
    common = MODEL+('test_seed','tracks')
    check(set(index)==set(product(POLICIES,('A','U'))) and
          set(charts)=={(str(i),) for i in range(int(ref['k']))},stem)
    check(all(key(v,common)==key(ref,common) for v in summaries+experts+cases),stem)
    unique(cases,('expert','first','second'))
    parents = ref['lineage'].split()
    for r in experts:
        n,b,c,h = map(int,key(r,('segments','pairs','chords','retained')))
        check(r['parent']==parents[int(r['expert'])] and 0<=h<=c<=b<=n*(n-1)//2 and
              0<=n<=int(ref['edges']),stem)
    for r in cases:
        i,j = int(r['first']),int(r['second'])
        check(0<=i<i+1<j<int(ref['n'])-1 and max(i%2000,j%2000)<1999 and
              parents[int(r['expert'])]==r['parent'],stem)
        valid = all(physical({k:float(r[p+'_'+k]) for k in FIELDS}) for p in ('dense','restart'))
        close = all(abs(float(r['dense_'+c])-float(r['restart_'+c]))<1.e-5 for c in 'uv')
        check(int(r['success'])==(valid and close),stem)
        for p in POLICIES:
            check(0<=int(r[p+'_A'])<=int(r[p+'_U'])<=int(r['success']),(p,stem))
    for (p,z),r in index.items():
        prefix = 'top_' if z=='A' else ''
        b = base[p]
        check(r['ordinary']==b['top' if z=='A' else 'hermite'] and
              r['ordinary_over05']==b[prefix+'over05'],('different candidate screen',stem,p,z))
        check(all(int(r[f])==sum(int(t[f]) for t in experts) for f in ('segments','pairs','chords','retained'))
              and int(r['pairs'])>=int(b['pairs']) and int(r['segments'])>=int(b['segments'])
              and int(r['checked'])==len(cases) and int(r['solved'])==sum(int(t['success']) for t in cases),p)
        check(int(r['ordinary'])+int(r['added'])==int(r['union'])<=int(r['retained']) and
              int(r['ordinary_over05'])<=int(r['over05'])<=int(r['union']) and
              0<=int(r['over10'])<=int(r['over05'])==int(r['kept'])+int(r['introduced'])
              and int(r['kept'])+int(r['lost'])==int(index['metric',z]['over05']),p)
        if z=='A':
            check(int(r['union'])<=int(index[p,'U']['union']),p)
        active = [a for a in cases if int(a[p+'_'+z])]
        audited = reduce_pairs(active,p,z,ode=True)
        check(int(r['confirmed'])==len(audited) and float(r['maximum'])==max(audited.values(),default=0.)
              and all(int(r[f'confirmed_over{q:02d}'])==sum(v>q/100 for v in audited.values())
                      for q in (5,10)),p)


def collect(src,contact):
    out = dict(union=[],screen=[],physical=[])
    models = {v['stem'] for v in contact}
    folder = src/'weaveUnion'
    check(len(models)==18 and {p.parent.name for p in folder.glob('*/cases.csv')}==models,'union jobs')
    for stem in sorted(models):
        data = [rows(folder/stem/f) for f in ('summary.csv','screen.csv','cases.csv')]
        audit(*data,{v['policy']:v for v in contact if v['stem']==stem})
        for batch,records in zip(out.values(),data):
            batch.extend(records)
    return out
