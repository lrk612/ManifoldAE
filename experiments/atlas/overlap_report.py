"""Reconcile ordered transitions, tangent audits and full sampler results."""
import argparse
import math
from pathlib import Path

from domain_report import SURFACES,compare
from probe_report import one
from report import HERE,rows,table


MODES = ('base','same_jet','same_focus','same_both','wide_core','wide_jet','wide_focus','wide_both')


def collect(root,dest,reference=HERE/'results'):
    def control(name):
        return {(r['name'],int(r['seed'])):r for r in rows(reference/f'probe_{name}.csv')
                if r['mode']=='bound'}
    previous,original = control('scores'),control('overlap')
    all_rows,checks,cycle = [],[],[]
    for name in SURFACES:
        for seed in (1,2,3):
            key = (name,seed)
            folder = f'{name}{seed}'
            old = previous[key]
            batch = rows(root/'overlapYa'/folder/'overlap.csv')
            if tuple(q['mode'] for q in batch)!=MODES:
                raise ValueError('Missing inverse ablation.')
            control_row = one(root/'overlapYd'/folder,'overlap')
            if control_row['mode']!='same_core':
                raise ValueError('Missing matched position fit.')
            batch.append(control_row)
            compare(batch[0],original[key],'roundtrip_max triple_c1_max outside transition_min',1.e-8)
            compare(batch[0],old,'soft hard',1.e-6)
            for item in batch:
                if (item['name'],int(item['seed']))!=key or float(item['match'])>1.e-10:
                    raise ValueError('Wrong model or endpoint.')
                compare(item,original[key],'ordered_pairs ordered_triples')
                if item['pairs']!=item['ordered_pairs'] or item['lost']!=item['outside']:
                    raise ValueError('Overlap sets changed.')
                if int(item['outside'])!=sum(int(item[t]) for t in ('tangent_only','normal_only','either','neither')):
                    raise ValueError('Unaccounted failures.')
                mode = item['mode']
                if mode not in ('same_jet','wide_jet'):
                    continue
                source = root/'overlapYb'/folder/mode
                rec,sample,mesh = (one(source,s) for s in ('scores','sample','mesh'))
                compare(rec,item,'hard soft',1.e-6)
                compare(sample,item,'norm',1.e-6)
                compare(sample,dict(v_before=old['v_after']),'v_before',1.e-6)
                for metric in ('edges','overlap_sites','sites','sigma_min','sigma_max'):
                    compare(mesh,{metric:old['mesh_'+metric]},metric,1.e-7)
                compare(mesh,original[key],'active samples triple_groups triple_points')
                if not all(int(sample[k+'_w1_finite'])==5000 for k in ('soft','hard')):
                    raise ValueError('Missing samples.')
                if not all(math.isfinite(float(sample[k])) for k in ('v_after','soft_w1','hard_w1')):
                    raise ValueError('Invalid generation.')
                checks.append(dict(name=name,seed=seed,mode=mode,**rec,**sample,
                                   **{'mesh_'+k:v for k,v in mesh.items()}))
            all_rows.extend(batch)
            variants = rows(root/'overlapYc'/folder/'return.csv')
            by_mode = {r['mode']:r for r in batch}
            controls = dict(base=by_mode['base'],same=by_mode['same_jet'],wide=by_mode['wide_jet'])
            if [(v['mode'],int(v['steps'])) for v in variants]!=[
                    (m,k) for m in controls for k in (0,1,3)]:
                raise ValueError('Incomplete return iteration.')
            for v in variants:
                if (v['name'],int(v['seed']))!=key:
                    raise ValueError('Wrong model for return iteration.')
                ref = controls[v['mode']]
                compare(v,ref,'pairs near')
                if int(v['steps'])==0:
                    compare(v,ref,'hard soft lost tangent_only normal_only either neither',1.e-8)
                if not all(math.isfinite(float(v[k])) for k in ('maximum','hard','soft')):
                    raise ValueError('Invalid return output.')
            cycle.extend(variants)
    dest.mkdir(exist_ok=True,parents=True)
    table(dest/'overlap_ablation.csv',all_rows)
    table(dest/'overlap_test.csv',checks)
    table(dest/'overlap_return.csv',cycle)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
