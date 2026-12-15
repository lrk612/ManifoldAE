"""Pair orientation training with fresh fold searches and the original collision inputs."""
from collections import defaultdict
from math import isfinite
from pathlib import Path

from report import rows


REF = Path(__file__).resolve().parent/'results'
KEYS = ('name','data_seed','seed','phase','trial')


def check(ok,where):
    if not ok:
        raise ValueError(f'Unpaired orientation result: {where}')


def stem(row):
    return '_'.join(row[k] for k in KEYS)


def reference(part):
    groups = defaultdict(list)
    for r in rows(REF/f'basin_tangent_{part}.csv'):
        if r.get('arm','source')=='source':
            groups[stem(r)].append(r)
    return groups


def compare(row,ref):
    # CSV files can omit unused columns when an entire arm has no hits.
    check(all(row.get(k,'')==v for k,v in ref.items()),(stem(ref),ref['expert']))


def validate_fold(r):
    hit = int(r['collision'])
    check(0<=hit<=int(r['singular'])<=1 and r['grid']=='192',r)
    if int(r['singular']):
        check(int(r['brackets'])>0 and float(r['sigma'])<1.e-8 and float(r['margin'])>-.5
              and float(r['left_det'])*float(r['right_det'])<0,r)
    if hit:
        margin = min(float(r['margin0']),float(r['margin1']))
        check(margin>-.5 and int(r['both_top'])==int(margin>0) and float(r['x_distance'])>1.e-5
              and float(r['z_distance'])<1.e-10 and float(r['decoded_distance'])<1.e-8,r)


def search(result,path,meta,training,fold,cases):
    arm = path.name
    for part,refs in [('fold',fold),('cases',cases)]:
        file = path/(part+'.csv')
        if not refs:
            check(not file.exists(),file)
            continue
        data = rows(file)
        check(len(data)==2*len(refs),file)
        # Each recheck emits the original network too. Verify every repetition,
        # but count source once per stem, including the separate witness.
        for label in ('source',arm):
            batch = [r for r in data if r['arm']==label]
            check(len(batch)==len(refs),file)
            for r,ref in zip(batch,refs):
                k = int(r['expert'])
                check(r['expert']==ref['expert'] and ref['cohort']==meta['cohort'],file)
                if part=='fold':
                    check(stem(r)==meta['stem'],file)
                    validate_fold(r)
                else:
                    check(all(r[c]==ref[c] for c in ('dx','margin0','margin1')) and
                          all(0<=float(r[c])<float('inf') for c in ('dz','dy','err0','err1')),file)
                fresh = label!='source'
                same = not fresh or training[k]['same_head']
                if same:
                    compare(dict(r,arm='source',**meta),ref)
                if fresh or arm=='center':
                    status = {key:training[k][key] for key in ('changed','same_model','same_head')}
                    if not fresh:
                        status.update(changed=0,same_model=1,same_head=1)
                    result['head_'+part].append({**meta,**r,**status})


def collect(root):
    """Validate both training arms for every model, plus focused Klein diagnostics."""
    result = dict(head_training=[],head_fold=[],head_cases=[])
    runs,folds,pairs = [reference(p) for p in ('training','fold','cases')]
    check((len(runs),len(folds),len(pairs))==(49,19,4),'published cohorts')
    check({p.parent.name for p in (root/'echoHead').glob('*/training.csv')}==set(runs),'head models')
    focus = set()
    for name,(ref,) in runs.items():
        meta = {f:ref[f] for f in (*KEYS,'cohort','mode')}
        meta.update(stem=name,k=ref['k'])
        k = int(ref['k'])
        check((ref['cohort']=='witness')==(name=='klein_1_11_diffusion_3'),name)
        check(len(folds[name])==(k if ref['name'] in ('torus','mobius','klein') else 0),name)
        check([r['expert'] for r in folds[name] if int(r['collision'])]==
              [r['expert'] for r in pairs[name]],name)
        gate = None
        for tag,arms in [('echoHead',('center','ring')),('echoDense',('dense','buffer'))]:
            if tag=='echoDense' and name not in focus:
                continue
            path = root/tag/name
            records = rows(path/'training.csv')
            check(len(records)==2*k,path)
            for arm in arms:
                group = [r for r in records if r['arm']==arm]
                check([int(r['expert']) for r in group]==list(range(k)),path)
                # Check double-precision hashes across arms. Published training
                # hashes were computed in single precision before the recheck.
                gate = gate or group[0]['gate']
                check(len(gate)==64,path)
                delta = int(group[0]['changed'])
                updates = sum(int(r['rounds'])>0 for r in group)
                check(updates<=delta<=2*updates and sum(int(r['owners']) for r in group)==5000,path)
                for j,r in enumerate(group):
                    check(all(r[f]==ref[f] for f in ('name','data_seed','seed','mode','trial','observations'))
                          and r['gate']==gate and int(r['changed'])==delta,path)
                    if arm!='center':
                        check(all(r.get(f)==center[j].get(f) for f in ('anchors','owners','eligible','level'))
                              and int(r['probes'])>=int(center[j]['probes']),path)
                    if r.get('before'):
                        before,after,drift = [float(r[f]) for f in ('before','after','drift')]
                        check(isfinite(before) and isfinite(after) and 0<=drift<=.010000001
                              and (int(r['rounds'])>0)==(before<.045),path)
                        if arm=='ring' and ref['name']=='klein' and before<.25:
                            focus.add(name)
                    else:
                        check(not int(r['rounds']) and (not int(r['probes']) or not int(r['owners'])),path)
                    r.update(**meta,same_model=int(not delta),same_head=int(not int(r['rounds'])))
                if arm=='center':
                    center = group
                result['head_training'].extend(group)
                if folds[name]:
                    search(result,path/arm,meta,group,folds[name],pairs[name])
    check(len(focus)==4 and {p.parent.name for p in (root/'echoDense').glob('*/training.csv')}==focus,
          'Klein refinement selection')
    return result
