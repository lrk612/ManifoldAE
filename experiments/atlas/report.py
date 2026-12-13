"""Collect the small audit tables from a run. Never read model weights."""
import argparse
import ast
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = ('circle','sphere','torus','mobius','klein')


def rows(path):
    with path.open(newline='',encoding='utf8') as f:
        return list(csv.DictReader(f))


def table(path, records):
    if not records:
        raise ValueError(f'No observations for {path.name}')
    fields = list(dict.fromkeys(k for row in records for k in row))
    with path.open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=fields,lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    print(path.name,len(records))


def tangent_results(folder):
    """Read the stdout of certify.py. Ignore unrelated jobs in the same logs."""
    for name in ('ranktest','bounds_md','screen1','screen2','screen3'):
        path = folder/(name+'.log')
        if not path.is_file():
            continue
        settings = None
        for line in path.read_text(encoding='utf8').splitlines():
            if line.startswith('Namespace(') and 'floor=' in line:
                settings = dict(re.findall(r"(\w+)=([^,)]+)",line))
            if settings and line.startswith('resolved '):
                parts = line.split()
                bounds = ast.literal_eval(line.split('sigma lower on resolved ')[1])
                yield dict(tag=settings['tag'].strip("'"),name=settings['name'].strip("'"),
                           start=settings['start'],margin=settings['margin'],floor=settings['floor'],
                           resolved=parts[1],unresolved=parts[3],min_sigma_bound=min(bounds))
                settings = None


def gather(root,dest,replicates):
    dest.mkdir(parents=True,exist_ok=True)
    geometry,domains,sampling,compatibility = [],[],[],[]
    main = ['base','cvel']
    controls = ['v7short','v7wide','euclid','graph2','local','graph4']
    runs = ['ar1','ar2','ar3','mdft1','mdft2','mdft3'] if replicates else []
    crossed = ['align1','align2','align3','paired','plainU2','plainU3'] if replicates else []
    runs += crossed
    for tag in main+controls+runs:
        n = 256 if tag in main else 96 if tag in controls else 128
        for name in NAMES:
            item, = rows(root/tag/f'{name}_{n}_0.5.csv')
            assert (item['tag'],item['name'])==(tag,name)
            geometry.append({k:item[k] for k in (
                'tag','name','K','active','hard','hard_max','soft','support_max','support_ok',
                'nondisk','flips','overlap_pairs','U_nondisk','U_flips','U_overlap_pairs',
                'seam_grid','seam_edges','seam_third_intervenes','seam_gap_median','seam_gap_p95',
                'seam_gap_max','seam_c1_median','seam_c1_p95','seam_overlap',
                'seam_transition_c1_p95','seam_cycle_jac_p95')})
            if tag not in controls:
                records = rows(root/tag/f'disk_{name}_256_0.5.csv')
                for domain in ('A','U'):
                    region = [r for r in records if r['domain']==domain]
                    domains.append(dict(tag=tag,name=name,domain=domain,grid=256,
                                        K=item['K'],active=len(region),
                                        passed=sum(int(r['pl_pass']) for r in region),
                                        failed_ids=' '.join(r['expert'] for r in region if r['pl_pass']=='0'),
                                        **{k:sum(int(r[k]) for r in region) for k in
                                           ('split_links','uncertain','degenerate','folds','contacts')}))
        if tag not in controls+crossed:
            m = 96 if tag.startswith('mdft') else 128
            compatibility.extend(rows(root/tag/f'compatibility_{m}_0.5.csv'))
    tags = main+['calibrated','stochastic','timescale','ar1','paired']
    if replicates:
        tags += ['adapt1','adapt2','adapt3']+[t for t in runs if t not in tags]
    for tag in tags:
        values = rows(root/tag/'generation.csv')
        assert {(r['system'],r['mode']) for r in values}=={(n,m) for n in NAMES for m in ('soft','hard')}
        sampling.extend(dict(tag=tag,**r) for r in values)
    for name,records in [('geometry',geometry),('domains',domains),('compatibility',compatibility),
                         ('generation',sampling)]:
        table(dest/(name+'.csv'),records)
    field = []
    for tag in ['uniform','chart_cal','aligned','aligned_cal']:
        for name in ['ks','lo','cylinder','fhn_stable']:
            path = root/'pde_transfer'/tag/f'{name}_scores.csv'
            if tag=='uniform' or path.is_file():
                field.extend(dict(run=tag,**r) for r in rows(path))
    table(dest/'fields.csv',field)
    table(dest/'field_probe.csv',rows(root/'field_probe.csv'))
    bounds,radial,inverse,edges = [],[],[],[]
    repeated = [f'{p}{s}' for p in ('mdft','edft') for s in (1,2,3)]
    for tag in ['cvel']+(repeated if replicates else []):
        edge = root/tag/'strip_edge_mobius_128_0.5.csv'
        if edge.exists():
            edges.extend(dict(tag=tag,**r) for r in rows(edge))
        for name in NAMES:
            path = root/tag/f'inverse_{name}_0.5.csv'
            if path.exists():
                inverse.extend(dict(tag=tag,**r) for r in rows(path))
            if name=='circle':
                continue
            method = 'sphere_bound' if name=='sphere' else 'pair_bound'
            n = 32 if name=='sphere' else 64
            path = root/tag/f'{method}_{name}_{n}_0.5.csv'
            if path.exists():
                bounds.extend(dict(tag=tag,method=method,**r) for r in rows(path))
            path = root/tag/f'radial_{name}_64_0.5.csv'
            if path.exists():
                radial.extend(dict(tag=tag,**r) for r in rows(path))
    if bounds:
        table(dest/'pairs.csv',bounds)
    if radial:
        table(dest/'radial.csv',radial)
    if inverse:
        table(dest/'inverse.csv',inverse)
    if edges:
        table(dest/'strip_edge.csv',edges)
    checked = []
    for seed in ((1,2,3) if replicates else ()):
        folder = root/f'edft{seed}'
        path = folder/'mobius_128_0.5.csv'
        if not path.exists():
            continue
        geom = rows(path)[0]
        result = dict(seed=seed,**{k:geom[k] for k in ('K','hard','soft','hard_max','support_max',
                      'seam_gap_median','seam_c1_median','seam_cycle_jac_p95','seam_overlap')})
        for domain in ('A','U'):
            for base,file,key in [('pl','disk_mobius_256_0.5.csv','pl_pass'),
                                  ('edge','strip_edge_mobius_128_0.5.csv','edge_pass')]:
                rec = [x for x in rows(folder/file) if x['domain']==domain]
                result[domain+'_'+base+'_pass'] = sum(int(r[key] or 0) for r in rec)
        checks = folder/'compatibility_96_0.5.csv'
        if checks.exists():
            row, = rows(checks)
            result.update({k:row[k] for k in ('max_secant','failed_secants','triple_points','cocycle_max')})
        for i,file in [('radial','radial_mobius_64_0.5.csv'),
                       ('pair','pair_bound_mobius_64_0.5.csv'),('inv','inverse_mobius_0.5.csv')]:
            if (folder/file).exists():
                rec = rows(folder/file)
                if i=='radial':
                    result['radial_failures'] = sum(1-int(r['radial_pass']) for r in rec)
                if i=='pair':
                    result['pair_unresolved'] = rec[-1]['undecided']
                if i=='inv':
                    result['inv_bound'] = rec[-1]['global_bound']
                    result['inv_unresolved'] = rec[-1]['unresolved']
        file = root/f'edgecal{seed}'/'generation.csv'
        if file.exists():
            for r in rows(file):
                result[r['mode']+'_w1'] = r['w1']
        checked.append(result)
    if checked:
        table(dest/'edge_models.csv',checked)
    ranks = list(tangent_results(root/'jobs'))
    if ranks:
        table(dest/'tangent.csv',ranks)
    for folder in ('applicability','edge_cover','coverage'):
        values = [r for f in sorted((root/folder).glob('*.csv')) for r in rows(f)]
        if values:
            table(dest/(folder+'.csv'),values)
    flow = root/'lorenz_cal.csv'
    table(dest/'lorenz.csv',rows(flow if flow.is_file() else root/'lorenz.csv'))
    series = []
    for path in sorted((root/'real_check'/'uniform').glob('*/scores.csv')):
        series.extend(rows(path))
    table(dest/'series.csv',series)
    extra = []
    for path in sorted((root/'real_refine'/'keep').glob('*/scores.csv')):
        extra.extend(rows(path))
    if extra:
        table(dest/'series_refine.csv',extra)
    independent = []
    for path in sorted((root/'general').glob('*/*.csv')):
        for r in rows(path):
            r.setdefault('edge_aware',int(path.parent.name.startswith('edge')))
            r.setdefault('multiscale',int(path.parent.name.startswith('scale')))
            r.setdefault('nn',40)
            if r['name']=='mobius':
                edge = path.parent/'refined'/'strip_edge_mobius_128_0.5.csv'
                if edge.exists() and r['model']=='atlas':
                    values = [x for x in rows(edge) if x['domain']=='U']
                    r['edge_passed'] = sum(int(x['edge_pass'] or 0) for x in values)
            independent.append(r)
    if independent:
        table(dest/'independent.csv',independent)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--replicates',action='store_true')
    args = p.parse_args()
    gather(args.root,args.dest,args.replicates)
