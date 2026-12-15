"""Keep Klein head and inverse-map controls paired, including the separate witness."""
from collections import defaultdict
from itertools import product
from math import isclose,isfinite

from echo_clip import reason
from echo_stress import validate
from report import HERE,rows,table


CHARTS = range(8)
GRIDS = (192,384)
COMMON = ('vertices','soft','hard','covered','double_ok','overlap')
PL = ('pieces','cuts','components','euler','boundaries','split_links','uncertain',
      'degenerate','folds','contacts','disk','pl_pass')


def check(ok,where):
    if not ok:
        raise ValueError(f'Inconsistent Klein evidence: {where}')


def indexed(data,keys,expected):
    result = {tuple(r[k] for k in keys):r for r in data}
    check(len(data)==len(result) and set(result)==set(expected),('missing/duplicate',keys))
    return result


def head_checks(batch):
    changed = [int(r['expert']) for r in batch if int(r['rounds'])]
    check(sorted(int(r['expert']) for r in batch)==list(CHARTS) and
          sum(int(r['owners']) for r in batch)==5000,'head charts')
    for r in batch:
        raw,drift,proxy,factor = map(float,(r[f] for f in ('raw_drift','drift','proxy_norm','factor')))
        probes = int(r['probes'])+int(r.get('added') or 0)
        check(len(changed)<=int(r['changed'])<=2*len(changed) and
              0<=int(r['rounds'])<=min(5,int(r['calls'])) and
              0<=int(r['negative'])<=int(r['weak'])<=probes and
              0<=int(r['remaining'])<=probes and 0<=int(r['raw_remaining'])<=probes and
              all(isfinite(float(r[f])) for f in ('before','after','raw_min')) and
              0<=raw<=proxy+1.e-10<float('inf') and isclose(factor,.01/max(.01,raw)) and
              isclose(drift,raw*factor,abs_tol=1.e-10) and
              isclose(drift,float(r['replayed_drift']),abs_tol=1.e-10) and drift<=.01+1.e-10,r)
        if factor==1.:
            check(isclose(float(r['raw_min']),float(r['after']),abs_tol=1.e-10)
                  and r['remaining']==r['raw_remaining'],r)
    return changed


def geometry(data,meta,prior):
    mesh = indexed(data,('n','arm','domain','expert'),
                   product(map(str,GRIDS),('prior','metric'),'AU',map(str,CHARTS)))
    for n,arm in product(map(str,GRIDS),('prior','metric')):
        ref = mesh[n,arm,'A','0']
        counts = {f:ref[f] for f in COMMON}
        total = int(ref['vertices'])
        check(total==int(n)**2 and all(0<=float(ref[c])<float('inf') for c in ('soft','hard'))
              and 0<=int(ref['double_ok'])<=min(int(ref['covered']),int(ref['overlap']))
              and max(int(ref['covered']),int(ref['overlap']))<=total,ref)
        for d in 'AU':
            part = [mesh[n,arm,d,str(k)] for k in CHARTS]
            for r in part:
                check(all(r[c]==counts[c] for c in COMMON) and
                      float(r['margin'])==(.5 if d=='U' else 0.) and int(r['pieces'])>0 and
                      all(int(r[c])>=0 for c in PL if c!='euler') and
                      int(r['disk']) in (0,1) and reason(r)==r['reason'],r)
                if arm=='prior':
                    # Inverse fitting must leave the prior and every coordinate map intact.
                    key = meta['stem'],n,d,r['expert']
                    signature = tuple(r[c] for c in (*PL,'overlap'))
                    check(prior.setdefault(key,signature)==signature,('prior',key))
            for field in PL:
                suffix = 'pass' if field=='pl_pass' else field
                counts[d+'_pl_'+suffix] = sum(int(r[field]) for r in part)
        yield dict(**meta,n=n,arm=arm,**counts)


def diagnostics(fine,fold):
    mesh = indexed(fine,('domain','expert'),product('AU',map(str,CHARTS)))
    check(sum(int(r['vertices']) for r in fine if r['domain']=='A')==512**2,'fine winners')
    for r in fine:
        validate(r,512)
        if r['domain']=='A':
            u = mesh['U',r['expert']]
            check(all(int(r[f])<=int(u[f]) for f in
                      ('vertices','edges','flips','join_edges','join_flips','zeros'))
                  and float(r['sigma_min'])>=float(u['sigma_min']),r)
    check(sorted(int(r['expert']) for r in fold)==list(CHARTS),'root search charts')
    for r in fold:
        check(int(r['grid'])==384 and int(r['probes'])==16*81 and
              0<=float(r['vertex_sigma_min'])<float('inf') and
              0<=int(r['collision'])<=int(r['singular'])<=min(1,int(r['brackets'])),r)
        if int(r['singular']):
            check(0<=float(r['sigma'])<1.e-8 and float(r['margin'])>-.5 and
                  float(r['left_det'])*float(r['right_det'])<0,r)
        if int(r['collision']):
            gap = min(float(r['margin0']),float(r['margin1']))
            check(gap>-.5 and int(r['both_top'])==int(gap>0) and float(r['x_distance'])>1.e-5
                  and 0<=float(r['z_distance'])<1.e-10 and 0<=float(r['decoded_distance'])<1.e-8,r)


def collect(root,dest):
    """Read only measurement tables. Validate all 15 jobs before emitting any table."""
    models = [r for r in rows(HERE/'results/echo_merge_branches.csv') if r['name']=='klein']
    heads = {r['stem'] for r in models}
    inverse = {r['stem']+'_'+u for r in models if int(r['changed']) for u in ('anchor','patch')}
    check(len(models)==len(heads)==7 and len(inverse)==8,'model manifest')
    for tag,expected in [('spanHead',heads),('spanInverse',inverse)]:
        check({p.parent.name for p in (root/tag).glob('*/*.csv')}==expected,tag)
    output,prior = defaultdict(list),{}
    for ref in models:
        stem = ref['stem']
        for update in (('head','anchor','patch') if int(ref['changed']) else ('head',)):
            head = update=='head'
            path = root/'spanHead'/stem if head else root/'spanInverse'/(stem+'_'+update)
            label = 'head_' if head else 'inverse_'
            training,summary = rows(path/'training.csv'),rows(path/'summary.csv')
            check(training and summary,path)
            meta = {k:ref[k] for k in ('stem','name','data_seed','seed','phase','trial',
                                        'observations','k','changed','cohort')}
            meta.update(weight=summary[0]['weight'],update=update)
            check(len(meta['weight'])==64 and meta['k']=='8',path)
            def add(part,batch):
                for r in batch:
                    required = ['name','data_seed','seed','trial','observations']
                    required += ['mode','k','changed'] if head else ['stem','phase','update','weight']
                    if part!='training':
                        required.append('weight')
                    check(all(r[c]==meta['phase' if c=='mode' else c] for c in required),path)
                    output[label+part].append({**meta,**r})
            add('training',training)
            add('summary',summary)
            output[label+'geometry'].extend(geometry(summary,meta,prior))
            if head:
                changed = head_checks(training)
                owners = {r['expert']:int(r['owners']) for r in training}
                anchor = {}
                continue
            check(sorted(int(r['expert']) for r in training)==sorted(changed),path)
            for r in training:
                k,n = r['expert'],int(r['points'])
                check(owners[k]<=anchor.setdefault(k,n)<=n<=5000*(25 if update=='patch' else 1)
                      and int(r['steps'])==120 and all(0<=float(r['rms'+i])<=float(r['worst'+i])
                      <float('inf') for i in '01'),r)
            fine,fold = rows(path/'fine.csv'),rows(path/'fold.csv')
            diagnostics(fine,fold)
            for part,batch in [('fine',fine),('fold',fold)]:
                add(part,[dict(r,arm='metric') for r in batch])
    for key,batch in output.items():
        table(dest/f'span_{key}.csv',batch)
    return dict(output)
