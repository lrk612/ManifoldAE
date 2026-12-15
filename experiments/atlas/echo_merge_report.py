"""Audit buffered coordinate training followed by a newly fitted cycle metric."""
from collections import defaultdict
from itertools import product
from math import isfinite

from basin_report import check,check_flow,check_samples
from echo_hold import FRESH,TEST
from echo_rank_report import KEYS,stem,validate_fold
from echo_stress import validate
from report import rows


def training(path,info,branch,control):
    """Lorenz uses the refined experts. The head-only control used the original K."""
    from echo_report import same
    batch = rows(path/'training.csv')
    k = int(branch['k'])
    delta = int(batch[0]['changed'])
    updates = sum(int(r['rounds'])>0 for r in batch)
    check([int(r['expert']) for r in batch]==list(range(k)) and
          updates<=delta<=2*updates and sum(int(r['owners']) for r in batch)==5000,path)
    for r in batch:
        check(all(r[f]==info[f] for f in ('name','data_seed','seed','mode','trial','observations'))
              and r['observations']==branch['observations'] and int(r['changed'])==delta
              and int(r['k'])==k and 0<=int(r['eligible'])<=int(r['anchors'])<=5000
              and 0<=int(r['owners'])<=int(r['anchors']) and 0<=int(r['rounds'])<=5
              and int(r['calls'])>=int(r['rounds']),path)
        if r.get('before'):
            probes = int(r['probes'])+int(r.get('added') or 0)
            check(all(isfinite(float(r[f])) for f in ('level','before','after','drift','factor'))
                  and 0<float(r['factor'])<=1 and float(r['level'])>0
                  and 0<=int(r['negative'])<=int(r['weak'])<=probes
                  and 0<=int(r['remaining'])<=probes and 0<=float(r['drift'])<=.010000001 and
                  (int(r['rounds'])>0)==(float(r['before'])<.045),path)
        else:
            check(not int(r['rounds']) and (not int(r['probes']) or not int(r['owners'])),path)
    if info['name']!='lorenz':
        # Identical heads and probes as the separate buffer experiment (or idle ring).
        check(len(control)==len(batch) and all(v==old.get(f,'') for r,old in zip(batch,control)
              for f,v in r.items()),path)
    if not delta:
        check(not (path/'branch.csv').exists() and info['cohort']=='paired',path)
        return batch,branch
    net, = rows(path/'branch.csv')
    check(all(net[f]==batch[0][f] for f in ('name','data_seed','seed','mode','trial','changed',
              'observations','k')) and net['learned']=='4096' and len(net['weight'])==64 and
          all(0<float(net[f])<float('inf') for f in ('scale','radius')),path)
    if info['cohort']=='paired':
        check(same(net,branch,['scale','radius'],0.),path)
    return batch,net


def unchanged(old):
    """Identity comparison: no gate change, same expert errors and same physical edges."""
    r = {key:old[key] for key in ('test_seed','observations','n','k','tracks','edges',
                                 'unavailable','soft','hard')}
    for k,v in old.items():
        if k.startswith('after_'):
            r[k] = r[k.replace('after_','before_')] = v
    r.update(changed=0,rescued=0,damaged=0,candidate_xor=0)
    n,f = int(old['after_switches']),int(old['after_fail'])
    total,bad = int(old['edges']),int(old['all_after_fail'])
    for g,size,count in [('both',n,f),('union',n,f),('left',0,0),('right',0,0),
                         ('neither',total-n,bad-f),('all',total,bad)]:
        r.update({g+'_'+k:v for k,v in dict(edges=size,before_fail=count,after_fail=count,
                                            rescued=0,damaged=0).items()})
    return r


def paired(r,old):
    """The old and new experts need not have the same uncovered lower bound."""
    draw = r['test_seed']
    check(all(r[k]==old[k] for k in ('test_seed','observations','n','k','tracks','edges')) and
          all(r[k]==old[k.replace('before_','after_')] for k in r if k.startswith('before_')),draw)
    n = int(r['n'])
    for side,extra in [('before','left'),('after','right')]:
        def value(field):
            return int(r[side+'_'+field])
        missing = int((old if side=='before' else r)['unavailable'])
        check(0<=missing<=n-value('covered')<=value('bad')<=n and 0<=value('overlap')<=n and
              n+value('overlap')<=value('points')<=n+(int(r['k'])-1)*value('overlap') and
              0<=value('double_ok')<=min(value('covered'),value('overlap')) and
              0<=value('inside')<=value('switches')==int(r['both_edges'])+int(r[extra+'_edges']) and
              value('fail')==int(r['both_'+side+'_fail'])+int(r[extra+'_'+side+'_fail']),draw)
    check(0<=int(r['changed'])<=n and int(r['left_edges'])+int(r['right_edges'])<=2*int(r['changed'])
          and abs(int(r['before_points'])-int(r['after_points']))<=int(r['candidate_xor'])<=n*int(r['k']) and
          int(r['before_bad'])-int(r['after_bad'])==int(r['rescued'])-int(r['damaged']) and
          0<=int(r['rescued'])<=int(r['before_bad']) and 0<=int(r['damaged'])<=int(r['after_bad'])
          and int(r['all_edges'])==int(old['edges']) and int(r['all_before_fail'])==int(old['all_after_fail']),draw)
    for field in ('edges','before_fail','after_fail','rescued','damaged'):
        union = sum(int(r[g+'_'+field]) for g in ('both','left','right'))
        check(union==int(r['union_'+field]) and int(r['all_'+field])==union+int(r['neither_'+field]),draw)
    for g in ('both','left','right','neither','union','all'):
        total,a,b,u,v = [int(r[g+'_'+f]) for f in ('edges','before_fail','after_fail','rescued','damaged')]
        check(0<=u<=a and 0<=v<=b and a-b==u-v and a+v<=total,draw)
    check(all(0<=float(r[f])<float('inf') for f in ('soft','hard','after_worst')),draw)
    return dict(r,before_unavailable=old['unavailable'],before_soft=old['soft'],before_hard=old['hard'])

def flow_tables(folder,previous,changed,rec,add):
    from echo_report import same
    old = {r['test_seed']:r for r in previous('holdout') if r['arm']=='metric'}
    check(set(old)=={str(TEST),str(FRESH)},folder)
    pairs = rows(folder/'paired.csv') if changed else [unchanged(r) for r in old.values()]
    check(len(pairs)==2 and {r['test_seed'] for r in pairs}==set(old),folder)
    add('paired',[paired(r,old[r['test_seed']]) for r in pairs])
    first, = [r for r in pairs if int(r['test_seed'])==TEST]
    if changed:
        def get(tag):
            return rows(folder/f"lorenz_{old[str(TEST)]['seed']}_{tag}.csv")
        summary, = get('split')
        charts,seams,copies = get('charts'),get('seams'),rows(folder/'replay.csv')
        check(all(r['arm']=='merged' and r['seed']==old[str(TEST)]['seed']
                  for r in [summary,*charts,*seams]),folder)
        original = {r['point']:r for r in previous('replay')}
        check(len(copies)==len(original) and {r['point'] for r in copies}==set(original),folder)
        for v in copies:
            ref = original[v['point']]
            check(v['arm']=='merged' and all(v[f]==ref[f] for f in ('data_seed','seed','mode',
                  'test_seed','replay_point','first','second','distance','expert')) and
                  int(v['accurate'])==int(max(float(v['left']),float(v['right']))<.05) and
                  int(v['distinct'])==(v['src']!=v['dst']) and
                  int(v['isolated'])==(v['accurate']=='1' and v['distinct']=='1' and v['shared']=='0'),folder)
    else:
        summary, = previous('flow')
        charts,seams,copies = map(previous,('charts','seams','replay'))
    flow = check_flow(summary,charts,seams,rec,folder)
    check(first['observations']==flow['tracks']==rec[1]['observations'] and
          same(first,rec[1],('soft','hard')) and int(first['after_bad'])==int(flow['failed']) and
          int(first['after_band_off_main'])==flow['outside'] and
          all(first['after_'+f]==flow[f] for f in ('switches','inside','fail','points','overlap',
                                                  'covered','double_ok')),folder)
    for label,f in [('band','components'),('top','owner_components')]:
        check(int(first['after_'+label+'_components'])==sum(int(r[f]) for r in charts),folder)
    for tag,batch in [('flow',[flow]),('charts',charts),('seams',seams),('replay',copies)]:
        add(tag,batch)


def fine(folder,k):
    batch = rows(folder/'fine.csv')
    check(len(batch)==2*k and {(r['domain'],int(r['expert'])) for r in batch}
          ==set(product(('A','U'),range(k))) and
          sum(int(v['vertices']) for v in batch if v['domain']=='A')==512**2,folder)
    for r in batch:
        validate(r,512)
    return batch


def shape_tables(folder,previous,changed,rec,net,add):
    if changed:
        from echo_report import collect_geometry
        collect_geometry(folder,net,rec[0],add)
        pair0, = rows(folder/'paired.csv')
        check(pair0['observations']==rec[0]['observations'] and pair0['n']==rec[0]['n'] and
              0<=int(pair0['changed'])<=int(pair0['n']) and
              0<=int(pair0['candidate_xor'])<=int(pair0['n'])*int(net['k']),folder)
    else:
        for tag in ('geometry','coarse','domains','mesh'):
            add(tag,previous(tag))
        pair0 = dict(n=rec[0]['n'],observations=rec[0]['observations'],changed=0,candidate_xor=0)
    add('paired',[pair0])
    k = int(net['k'])
    if net['name'] in ('mobius','torus','klein'):
        folds = rows(folder/'fold.csv') if changed else previous('fold')
        check([int(r['expert']) for r in folds]==list(range(k)),folder)
        for v in folds:
            check(stem(v)==folder.name,folder)
            validate_fold(v)
        add('fold',folds)
    if net['name']=='klein':
        base = fine(folder.parents[1]/'echoMetricFine'/folder.name,k)
        add('metric_fine',base)
        add('fine',fine(folder,k) if changed else base)


def collect_merged(root,out,cache):
    """Account for every configuration, including exact reuse and the separate witness."""
    heads,prior = defaultdict(list),defaultdict(list)
    for r in out['head_training']:
        heads[r['stem']].append(r)
    check(len(heads)==49 and {p.parent.name for p in (root/'echoMerge').glob('*/training.csv')}
          ==set(heads),'Incomplete buffered runs')
    for tag in ('branches','reconstruction','samples','holdout','flow','charts','seams','replay',
                'geometry','coarse','domains','mesh','fold','head_reconstruction','head_samples'):
        for r in out[tag]:
            if tag.startswith('head_') and r['arm']!='source':
                continue
            identifier = stem(r) if tag!='holdout' else stem(dict(r,phase=r['mode']))
            prior[identifier,tag].append(r)
    for name,group in heads.items():
        info = group[0]
        meta = {k:info[k] for k in (*KEYS,'stem','cohort')}
        n,d,s,m,t = [info[k] for k in KEYS]
        witness = info['cohort']=='witness'
        check(stem(info)==name and witness==(name=='klein_1_11_diffusion_3'),name)
        def previous(tag):
            return prior[name,tag]
        if witness:
            # No metric-only reconstruction exists for this diagnostic initialization.
            # Its source controls here verify observations and draws, never performance.
            branch = info
        else:
            branch, = [r for r in previous('branches') if r['stage']!='echoDraw']
        control = [r for r in group if r['arm']=='buffer'] or [r for r in group if r['arm']=='ring']
        path = root/'echoMerge'/name
        batch,net = training(path,info,branch,control)
        changed = int(batch[0]['changed'])
        check(not witness or changed,name)

        def add(part,records):
            reference = part=='metric_fine'
            target = part if reference else 'merge_'+part
            changes = 0 if reference else changed
            reused = int(not changes and part not in ('training','metric_fine'))
            for r in records:
                # In paired.csv "changed" counts changed Top1 assignments.
                delta = r['changed'] if part=='paired' else changes
                out.setdefault(target,[]).append({**r,**meta,'changed':delta,'head_changes':changes,'reused':reused})

        add('training',batch)
        add('branches',[net])
        old = previous('head_reconstruction' if witness else 'reconstruction')
        rec = rows(path/'reconstruction.csv') if changed else old
        check(len(old)==len(rec)==2 and [v['policy'] for v in rec]==['raw','timed']
              and all(r[k]==u[k] for r,u in zip(rec,old) for k in ('n','observations','policy'))
              and rec[0]['hard']==rec[1]['hard'] and
              all(0<=float(r[f])<float('inf') for r in rec for f in ('hard','soft')),name)
        add('reconstruction',rec)
        if n=='lorenz':
            flow_tables(path,previous,changed,rec,add)
        else:
            shape_tables(path,previous,changed,rec,net,add)
        if m=='diffusion':
            old = previous('head_samples') if witness else [
                r for r in previous('samples') if r['arm']=='tempered']
            samples = rows(root/'echoMergeGen'/name/'samples.csv') if changed else old
            for g in (old,samples):
                check_samples(g,cache,(n,d,s))
            check(all(v['arm']=='tempered' and v['weight']==net['weight'] and
                      (not changed or v['base']=='buffer') and
                      v['parameters']==old[0]['parameters'] and v['recalibrated']=='1' and
                      int(v['learned'])==4096 and (v['name'],v['data_seed'],v['seed'],v['trial'])==(n,d,s,t)
                      and all(0<=float(v[f])<=1.e-9 for f in ('soft_delta','hard_delta'))
                      for v in samples),name)
            add('samples',samples)
    for tag,size in dict(reconstruction=98,samples=150,geometry=31,flow=18,paired=67,
                         fold=128,fine=112,replay=64).items():
        check(len(out['merge_'+tag])==size,tag)
    check(len(out['metric_fine'])==112,'Incomplete reference grids')
