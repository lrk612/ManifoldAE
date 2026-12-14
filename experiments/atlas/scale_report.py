"""Pair the original and fresh trajectories and the four independent sampling seeds."""
import argparse
from itertools import product
import math
from pathlib import Path

from boundary_report import ENDPOINTS,POLICIES,validate
from domain_report import compare
from readout_report import aggregate
from regression_report import CASES,KS,LORENZ,check_chart,check_test
from report import HERE,rows,table


TAGS = ('base','noise_cov','transfer','tangent','shared','least','screen','screen_c1','initial')
SPLITS = {
    'BL':dict(ks={k:KS[k] for k in ('standard','bursts')},lorenz=LORENZ),
    'BM':dict(ks={'extra':(210,200,None)},lorenz={s:(20000,19990,None) for s in ('20270118','20270125')})}
ANCHOR = {'base':'raw_safe','noise_cov':'raw_noise_cov'}
TRAIN = 'owned train_support train_errors max_train train_pairs train_bad train_flat train_rho train_min_slope'


def read(path,**axes):
    data = {}
    for r in rows(path):
        key = tuple(r[k] for k in axes)
        if key in data or None in r:
            raise ValueError(f'Duplicate or malformed row {key} in {path}.')
        for k,v in r.items():
            if k in ('name',*axes):
                continue
            if path.stem=='charts' and v=='' and k.endswith(('_rho','_min_slope','max_test','max_train')):
                continue
            if not v or not 0<=float(v)<math.inf:
                raise ValueError(f'Invalid {k} in {path}.')
        data[key] = r
    if set(data)!=set(product(*axes.values())):
        raise ValueError(f'Incomplete comparison in {path}.')
    return data


def controls(data,reference):
    # Refit already measures rescued/damaged relative to raw_safe. Its original
    # generation distances use a different noise seed and belong to neither split.
    for name,extra in [('scores',''),('charts','expert'),('boundary','policy')]:
        fields = ('case split tag '+extra).split()
        def key(r,tag):
            return tuple(tag if k=='tag' else r[k] for k in fields)
        old = [r for r in rows(reference/f'refit_{name}.csv') if r['tag'] in ANCHOR.values()
               and r['split']!='val_bursts']
        refs = {key(r,r['tag']):r for r in old}
        if len(refs)!=len(old):
            raise ValueError('Duplicate refit control.')
        for r in data[name]:
            if r['study']!='BL' or r['tag'] not in ANCHOR:
                continue
            ref = refs.pop(key(r,ANCHOR[r['tag']]),None)
            if not ref or r.keys()-{'study'}!=ref.keys()-{'study','soft_w1','hard_w1'}:
                raise ValueError(f'Changed refit schema or missing {name} control.')
            compare(r,ref,' '.join(sorted(r.keys()-{'tag','study'})),1.e-9)
        if refs:
            raise ValueError('Missing original comparisons.')


def draws(root,case,name,K,tags,study,seeds):
    for seed in seeds:
        group = read(root/('study'+study)/case/f'{seed}.csv',tag=tags)
        for tag in tags:
            r = group[tag,]
            if int(r['seed'])!=seed or r['name']!=name or int(r['K'])!=K:
                raise ValueError('Wrong model or sampling seed.')
            delta = {}
            for mode in ('soft','hard'):
                k = mode+'_w1'
                delta[mode+'_delta'] = float(r[k])-float(group['base',][k])
            yield dict(case=case,study=study,**r,**delta)


def gather(root,tags=TAGS,chord=False,*,studies=SPLITS,sampling=None,unguarded=(),replay=None,
           changed_codes=(),layout=None):
    data = dict(scores=[],charts=[],boundary=[],draws=[])
    training = {}
    for case,K in CASES.items():
        name = 'ks' if case.startswith('ks') else 'lorenz'
        experts = tuple(map(str,range(K)))
        for study,systems in studies.items():
            splits = systems[name]
            if chord:
                study = {'BL':'BU','BM':'BV'}[study]
            folder = root/('study'+study)/case
            scores = read(folder/'scores.csv',split=splits,tag=tags)
            charts = read(folder/'charts.csv',split=splits,tag=tags,expert=experts)
            boundary = read(folder/'boundary.csv',split=splits,tag=tags,policy=POLICIES)
            info = dict(case=case,study=study)
            for split,tag in product(splits,tags):
                r = scores[split,tag]
                group = [charts[split,tag,i] for i in experts]
                if (r['name']!=name or int(r['K'])!=K or int(r['d'])!=2
                        or sum(int(q['owned']) for q in group)!=(4096 if name=='ks' else 5000)
                        or split=='extra' and int(r['switches'])!=4):
                    raise ValueError('Wrong model, training pool or KS transition window.')
                base = scores[split,'base']
                # A separate layout audit can verify the grouped mixture exactly.
                # Keep the original per-expert loop discrepancy in the output.
                checked = r
                if layout is not None:
                    audit = layout[case,tag]
                    compare(audit,r,'noisy_check',0.)
                    if (float(audit['grouped'])!=0. or float(audit['double_grouped'])!=0.
                            or float(audit['mixed_ratio'])>5.e-5 or float(audit['double_noisy_check'])>1.e-10):
                        raise ValueError('Mixture mismatch in independent layout replay.')
                    if float(r['noisy_check'])>5.e-5:
                        if not int(audit['native_rejected']):
                            raise ValueError('Missing native mixture failure flag.')
                        checked = dict(r,noisy_check=audit['double_noisy_check'])
                check_test(checked,base,splits[split],group,guarded=tag not in unguarded)
                if (int(r['rescued'])>int(base['owner_bad'])
                        or int(r['damaged'])>int(r['n'])-int(base['owner_bad'])
                        or tag=='base' and (int(r['rescued']) or int(r['damaged']))):
                    raise ValueError('Incorrect comparison against raw_safe.')
                for q in group:
                    i = q['expert']
                    ref = charts[split,'base',i]
                    if chord and tag!='base':
                        compare(q,ref,'owned train_support test_support')
                        ref = charts[split,'chord',i]
                    if tag=='initial' or tag in changed_codes:
                        # A re-encoded chart keeps the gate but may change all code slopes.
                        ref = {**q,**{k:ref[k] for k in ('owned','train_support','test_support')}}
                    check_chart(q,ref)
                    compare(q,training.setdefault((case,tag,i),q),TRAIN,1.e-8)
                    data['charts'].append(dict(**info,name=name,**q))
                data['scores'].append(dict(**info,**r,**aggregate(group)))
                for policy in POLICIES:
                    side = boundary[split,tag,policy]
                    validate(side,r if replay is None else replay(case,side,r))
                    compare(side,boundary[split,tag,'line'],' '.join((*ENDPOINTS,'side_max','gap_max')),0.)
                    compare(side,boundary[split,'base',policy],'switches inside valid interrupted eq_error',0.)
                    data['boundary'].append(dict(**info,K=K,d=2,name=name,**side))
        study,seeds = sampling or (('BS',range(9201,9203)) if chord else ('BN',range(9201,9205)))
        data['draws'].extend(draws(root,case,name,K,tags,study,seeds))
    return data


def collect(root,dest,reference=HERE/'results'):
    data = gather(root)
    controls(data,reference)
    dest.mkdir(parents=True,exist_ok=True)
    for key,batch in data.items():
        table(dest/f'scale_{key}.csv',batch)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--reference',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest,cfg.reference)
