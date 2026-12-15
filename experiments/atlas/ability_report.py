"""Assemble gate-only controls. Check unchanged cells and the paired trajectory baseline."""
import argparse
import math
from pathlib import Path

from origin_report import SEEDS, DRAWS, check, shared, take
from report import rows, table

HERE = Path(__file__).resolve().parent
NAMES = ('circle','sphere','torus','mobius','klein','lorenz')
ROOTS = ('abilityFit','abilityStrict')
ARMS = ('point','set','local')
CELLS = [('original','start')]+[(r,a) for r in ROOTS for a in ARMS]


def group(records,keys,expected,context):
    mapping = {tuple(r[k] for k in keys):r for r in records}
    check(len(records)==len(mapping) and set(mapping)==set(expected),context)
    return mapping


def cells(path,seed,key=None,values=(),**meta):
    batch = take(path,seed=seed,**meta)
    fields = ['root','arm']
    expected = CELLS
    if key:
        fields.append(key)
        expected = [(*c,v) for c in CELLS for v in values]
    return group(batch,fields,expected,path)


def training(src,name,seed,out):
    train = {}
    for root,tol in zip(ROOTS,(.05,.01)):
        path = src/root/f'{name}_{seed}_train.csv'
        batch = take(path,name=name,seed=seed,data_seed=31 if seed==29 else 1)
        check(tuple(r['arm'] for r in batch)==ARMS,path)
        shared(batch,('target_n','failed','uncovered','steps','tolerance'),path)
        for row in batch:
            train[root,row['arm']] = row
            check(float(row['tolerance'])==tol and int(row['steps'])==(3000 if int(row['target_n']) else 0),path)
            check(int(row['new_failed'])==int(row['failed'])-int(row['rescued'])+int(row['damaged']),path)
            if row['steps']=='0':
                check(row['old']==row['new'] and row['changed']=='0',path)
            out.append(dict(root=root,**row))
    shared(list(train.values()),('source','observations','old','train_n','before_extra'),name)
    return train


def unchanged(left,right,context):
    for k,v in left.items():
        if k not in ('arm','root','reused','identical'):
            check(right[k]==v,(context,k))


def widths(path,name,seed,train=None):
    meta = {} if name=='lorenz' else dict(name=name,data_seed=31 if seed==29 else 1)
    records = cells(path,seed,'policy',('raw','matched'),**meta)
    for c in CELLS:
        original = records['original','start','raw']
        match = records[c+('matched',)]
        check(abs(int(match['train_extra'])-int(original['train_extra']))<=1,path)
        for key in ('matched','raw'):
            r = records[c+(key,)]
            check(int(r['double_ok'])<=int(r['double'])<=int(r['extra']),path)
            if train and c in train and train[c]['steps']=='0':
                unchanged(records['original','start',key],r,path)
    return list(records.values())


def analytic(src,name,seed,train,out):
    def path(kind):
        return src/'abilitySurface'/f'{name}_{seed}_{kind}.csv'
    stats = cells(path('geometry'),seed,name=name,data_seed=31 if seed==29 else 1)
    domain = group(take(path('domain'),name=name,seed=seed),('root','arm','grid','region'),
                   [(*c,g,r) for c in CELLS for g in ('96','192') for r in ('band','tie')],name)
    for c,row in stats.items():
        copy = c in train and train[c]['steps']=='0'
        check(int(row['reused'])==copy and int(row['identical'])==(copy or c not in train),(name,c))
        if copy:
            unchanged(stats['original','start'],row,name)
        for key in ('band','tie'):
            checks = int(domain[c+('96',key)]['checks'])
            expected = int(row['ordered_pairs']) if key=='band' else 2*int(row['seam_edges'])
            check(checks==expected,(name,c,key))
            if copy:
                for g in ('96','192'):
                    unchanged(domain['original','start',g,key],domain[c+(g,key)],name)
    out['geometry'].extend(stats.values())
    out['domain'].extend(domain.values())
    out['width'].extend(widths(path('width'),name,seed,train))


def lorenz(src,seed,out,ref):
    def path(kind):
        return src/'abilityFlow'/f'lorenz_{seed}_{kind}.csv'
    frames = cells(path('frames'),seed)
    edge = cells(path('edge'),seed)
    tracks = cells(path('tracks'),seed,'path',tuple(map(str,range(10))))
    ties = cells(path('boundary'),seed,'policy',('line','hermite'))
    sites = ('endpoints','tie')
    groups = ('kept','added')
    pair = group(take(src/'abilityPair'/f'lorenz_{seed}_pairs.csv',seed=seed),
                 ('root','arm','site','group'),[(*c,s,g) for c in CELLS for s in sites for g in groups],seed)
    shared([*frames.values(),*tracks.values(),*ties.values(),*edge.values()],('radius','tracks'),seed)
    shared(list(frames.values()),('failed','owner','edges','any_ok','no_common','no_expert'),seed)
    for c,r in frames.items():
        by_track = [tracks[c+(str(i),)] for i in range(10)]
        check(sum(int(t['hard_bad']) for t in by_track)==int(r['new_failed']),c)
        check(sum(int(t['switches']) for t in by_track)==int(r['switches']),c)
        check(int(r['new_failed'])==int(r['failed'])-int(r['rescued'])+int(r['damaged']),c)
        check(int(r['fixed_owner'])==int(r['owner'])-int(r['fixed_rescued'])+int(r['fixed_damaged']),c)
        check(int(r['switches'])==int(r['kept'])+int(r['added'])==int(edge[c]['switches']),c)
        tie = ties[c+('hermite',)]
        check(int(tie['fail'])==int(r['switches'])-int(r['both_ok']),c)
        check(int(tie['valid'])+int(tie['interrupted'])==int(r['switches']),c)
        for site,n,bad in [('endpoints','switches','fail'),('tie','valid','tie_fail')]:
            split = [pair[c+(site,g)] for g in groups]
            check(sum(int(a['total']) for a in split)==int(tie[n]),c)
            check(sum(int(a['fail']) for a in split)==int(tie[bad]),c)
            for a in split:
                check(int(a['fail'])==sum(int(a[k]) for k in ('none','one','multiple')),a)
        record = {**r,**edge[c]}
        for mode in ('soft','hard'):
            record[mode] = math.sqrt(sum(float(t[mode])**2 for t in by_track)/len(by_track))
        out['flow'].append(record)
    for title,batch,key,fields in [
            ('tracks',tracks,'path',('switches','tracks','hard_bad','hard','soft')),
            ('boundary',ties,'policy',('switches','tracks','fail','failed_owner','valid','tie_fail'))]:
        old = [r for r in rows(ref/f'cross_flow_{title}.csv') if int(r['seed'])==seed and r['arm']=='start']
        check(len(old)==len(batch)//len(CELLS),title)
        for base in old:
            current = batch['original','start',base[key]]
            check(all(base[k]==current[k] for k in fields),(title,seed))
    out['tracks'].extend(tracks.values())
    out['boundary'].extend(ties.values())
    out['pairs'].extend(pair.values())
    out['flow_width'].extend(widths(path('width'),'lorenz',seed))


def samples(src,name,seed,train,ref):
    refname = 'cross_flow_samples' if name=='lorenz' else 'cross_generation'
    expected = [(str(d),m) for d in DRAWS for m in ('soft','hard')]
    initial = group([r for r in rows(ref/f'{refname}.csv') if r.get('system','lorenz')==name
                     and int(r['seed'])==seed and r['arm']=='start'],('draw','mode'),expected,name)
    for root,arm in CELLS[1:]:
        path = src/'abilityDraw'/f'{name}_{seed}_{root}_{arm}_samples.csv'
        gen = group(take(path,root=root,arm=arm,name=name,seed=seed),('draw','mode'),expected,path)
        for key,row in gen.items():
            base = initial[key]
            check(all(row[k]==base[k] for k in ('initial','n','steps','switch')),path)
            check(float(row['soft_delta'])<1.e-5 and row['start_w1']==base['w1'],path)
            check(int(row['reused'])==(train[root,arm]['steps']=='0'),path)
            if int(row['reused']):
                check(row['w1']==base['w1'],path)
            yield row


def bridge(src,seed,out):
    folder = src/'abilityBridge'
    arms = ('owner','dual','flex_owner','flex_dual')
    meta = take(folder/f'lorenz_{seed}_train.csv',seed=seed)
    shared(meta,('edges','candidates','gate','graph','observations','steps','batch'),seed)
    check(tuple(r['arm'] for r in meta)==arms,seed)
    def baseline(key):
        return [r for r in out[key] if r['arm']=='set' and r['root']=='abilityFit'
                and int(r['seed'])==seed and r.get('name','lorenz')=='lorenz']
    start, = baseline('flow')
    trained, = baseline('training')
    check(meta[0]['gate']==trained['new'] and meta[0]['observations']==trained['observations'],seed)
    audit = take(folder/f'lorenz_{seed}_audit.csv',seed=seed)
    check(tuple(r['arm'] for r in audit)==('start',*arms),seed)
    shared(audit,('tracks','switches','inside','valid','interrupted'),seed)
    for k in ('soft','hard','switches','tracks','failed_owner','gap_p95','c1_p95'):
        check(str(start[k])==audit[0][k],(seed,k))
    check(int(audit[0]['fail'])==int(start['switches'])-int(start['both_ok']),seed)
    for row in audit:
        out['bridge'].append({**meta[0],**row,'steps':0 if row['arm']=='start' else meta[0]['steps']})
    expected = [(str(d),m) for d in DRAWS for m in ('soft','hard')]
    ref = group(baseline('samples'),('draw','mode'),expected,seed)
    for arm in arms:
        dst = folder/f'lorenz_{seed}_{arm}_w1.csv'
        gen = group(take(dst,arm=arm,seed=seed),('draw','mode'),expected,dst)
        for key,row in gen.items():
            check(all(row[k]==ref[key][k] for k in ('n','steps','initial','switch')),dst)
            check(float(row['soft_delta'])<1.e-5,dst)
            out['bridge_w1'].append(dict(**row,gate_w1=ref[key]['w1']))


def collect(src,dest,ref=HERE/'results'):
    out = {k:[] for k in ('training','geometry','domain','width','flow','tracks','boundary',
                         'pairs','flow_width','samples','bridge','bridge_w1')}
    for name in NAMES:
        for seed in (SEEDS if name=='lorenz' else (*SEEDS,29)):
            train = training(src,name,seed,out['training'])
            if name=='lorenz':
                lorenz(src,seed,out,ref)
            else:
                analytic(src,name,seed,train,out)
            if seed in SEEDS:
                out['samples'].extend(samples(src,name,seed,train,ref))
    for seed in SEEDS:
        bridge(src,seed,out)
    dest.mkdir(exist_ok=True,parents=True)
    for k,batch in out.items():
        table(dest/f'ability_{k}.csv',batch)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    args = p.parse_args()
    collect(args.source,args.dest)
