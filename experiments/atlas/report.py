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
    for name in ('ranktest','bounds_md','screen1','screen2','screen3',
                 'scaleAudit','interval5','interval6','interval7','retryBound','fine_bound','probeverify',
                 *('audit_'+s for s in NAMES),*('check12_'+s for s in NAMES),
                 *('verifyD_'+s for s in NAMES)):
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


def label_mixtures(records,feature):
    """Keep the optional feature-space control distinct from output-space Soft."""
    for row in records:
        if feature:
            row = {('feature'+k[4:] if k=='soft' or k.startswith('soft_') else k):v
                   for k,v in row.items()}
            if row.get('mode')=='soft':
                row['mode']='feature'
        yield row


def supplementary(root,dest):
    cross = []
    for path in sorted(root.glob('cross[0-9]*/choices_*.csv')):
        trials = rows(path)
        name = trials[-1]['name']
        results = path.parent/f'{name}.csv'
        if not results.is_file():
            continue
        method = rows(results)
        assert trials[-1]['decision']=='accepted' and [r['model'] for r in method]==['v7','atlas']
        boundary = path.parent/'strip_edge_mobius_128_0.5.csv'
        if name=='mobius' and boundary.exists():
            for domain in ('A','U'):
                method[1][domain+'_edge'] = sum(int(v['edge_pass']) for v in rows(boundary)
                                                if v['domain']==domain)
        cross.extend(dict(tag=path.parent.name,**r) for r in method)
    if cross:
        table(dest/'matched_pairs.csv',cross)
    all_pairs = [r for p in sorted((root/'secant_audit').rglob('*.csv')) for r in rows(p)]
    if all_pairs:
        table(dest/'secant_audit.csv',all_pairs)
    routing = []
    for path in sorted(root.glob('route*/closed.csv')):
        actual = rows(path.parent/'flow.csv')
        for r in rows(path):
            tag = r['tag']
            if tag==r['source']:
                if any(s['tag']==tag for s in routing):
                    continue
                scores = rows((root/tag).parent/'flow.csv')
                audit = rows(root/tag/'audit_lorenz.csv')
                r.update(accepted=sum(int(c['accepted']) for c in audit))
            else:
                scores = actual
                audit = rows(root/tag/'audit_lorenz.csv')
                r.update(uncovered=audit[0]['uncovered'],violations=audit[0]['violations'],
                         accepted=sum(int(c['accepted']) for c in audit))
            traj = [v for v in scores if v['tag']==tag]
            if len(traj)!=10:
                raise ValueError(f'Expected ten trajectories for {tag}')
            r.update({k:traj[0][k] for k in ('hard','soft','hard_w1','soft_w1')})
            r.update(worst=max(float(v['worst_error']) for v in traj))
            routing.append(r)
    if routing:
        table(dest/'reroute.csv',routing)
    floor = [r for path in sorted((root/'metric_floor').glob('*.csv')) for r in rows(path)]
    if floor:
        table(dest/'metric_floor.csv',floor)
    limits = [r for path in sorted((root/'graph_limit').glob('*.csv')) for r in rows(path)]
    if limits:
        table(dest/'graph_limit.csv',limits)
    # These experiments use observation-space mixing in both training and evaluation.
    fields = [dict(run=tag,**r) for tag in ('matched','matched_cal')
              for p in sorted((root/'pde_transfer'/tag).glob('*_scores.csv')) for r in rows(p)]
    if fields:
        table(dest/'matched_fields.csv',fields)
    series = [r for p in sorted((root/'real_refine'/'matched').glob('*/scores.csv')) for r in rows(p)]
    if series:
        table(dest/'matched_series.csv',series)
    transfer = [r for p in sorted((root/'soft_transfer').glob('*.csv')) for r in rows(p)]
    if transfer:
        table(dest/'soft_transfer.csv',transfer)
    outputs = [r for p in sorted((root/'output_mix').rglob('*.csv')) for r in rows(p)]
    if outputs:
        for record in outputs:
            if 'grid_grid' in record:
                record['grid_size'] = record.pop('grid_grid')
        table(dest/'output_mix.csv',outputs)
    index = {(r['tag'],r['name']):r for r in outputs if r['seed']=='1'}
    modes = []
    for file in sorted(root.glob('*/partition_*_128.csv')):
        records = rows(file)
        first = records[0]
        if [r['kind'] for r in records]==['soft','partition']:
            first['kind']='feature'
            obs = index.get((first['tag'],first['name']))
            if obs and obs.get('grid_size'):
                assert (first['grid'],first['collar'])==(obs['grid_size'],obs['grid_collar'])
                results = {k[5:]:v for k,v in obs.items() if k.startswith('grid_')}
                results['grid'] = results.pop('size')
                records.append(dict(tag=first['tag'],name=first['name'],kind='output',
                                    **results,w1=obs['output_w1'],support_dist=obs['output_support']))
        power = file.with_name(file.name.replace('partition_','power_',1))
        if power.exists():
            records.extend(rows(power))
        modes.extend(records)
    if modes:
        table(dest/'partition.csv',modes)
    choices = []
    groups = ('unified*','check[0-9]*','fine[0-9]*','probe[0-9]*','matched*','cross[0-9]*')
    logs = [p for pat in groups for p in root.glob(pat+'/choices_*.csv')]
    for file in sorted(logs):
        tag = file.parent.name
        trials = rows(file)
        name = trials[-1]['name']
        row = dict(tag=tag,**trials[-1])
        if (row['decision']=='accepted' and (file.parent/f'{name}_128_0.5.csv').exists()
                and (file.parent/f'disk_{name}_256_0.5.csv').exists()):
            geom, = rows(file.parent/f'{name}_128_0.5.csv')
            row.update(output=geom['blend'])
            row.update({k:geom[k] for k in ('hard','hard_max','support_max','seam_edges','seam_overlap',
                                            'seam_gap_median','seam_c1_median')})
            disk = rows(file.parent/f'disk_{name}_256_0.5.csv')
            boundary = file.parent/f'strip_edge_{name}_128_0.5.csv'
            for group in ('A','U'):
                row[group] = sum(int(r['pl_pass']) for r in disk if r['domain']==group)
                if boundary.is_file():
                    row[group+'_edge'] = sum(int(r['edge_pass']) for r in rows(boundary)
                                             if r['domain']==group)
            if (tag,name) in index:
                obs = index[tag,name]
                assert abs(float(obs['output_rms'])-float(geom['blend']))<1.e-7
                row.update(output=obs['output_rms'],output_w1=obs['output_w1'])
        choices.extend(dict(tag=tag,**r) for r in trials[:-1])
        choices.append(row)
    if choices:
        table(dest/'unified.csv',choices)
    if (root/'gap_map.csv').exists():
        table(dest/'gap_map.csv',rows(root/'gap_map.csv'))
    comparisons = []
    for file in sorted(root.glob('split*/search.csv')):
        for record in rows(file)[-2:]:
            method = record['method']
            checks = file.parent/method/'audit.csv'
            if checks.is_file():
                records = rows(checks)
                record.update(admitted=sum(int(r['accepted']) for r in records),
                              train_max=max(float(r['max_error']) for r in records if r['max_error']),
                              secant=max(float(r['max_secant']) for r in records if r['max_secant']))
            flow = file.parent/'flow.csv'
            if flow.is_file():
                values = [r for r in rows(flow) if r['tag']==file.parent.name+'/'+method]
                record.update({k:values[0][k] for k in ('soft','hard','hard_w1','soft_w1')})
                record.update(both=sum(int(r['both_ok']) for r in values),
                              switches=sum(int(r['switches']) for r in values),
                              worst=max(float(r['worst_error']) for r in values))
            comparisons.append(record)
    if comparisons:
        table(dest/'local_split.csv',comparisons)
    risk = []
    files = list(root.glob('risk*/r[01]/audit_*.csv')) + list(root.glob('replay*/audit_*.csv'))
    extensions = []
    files += list(root.glob('extend*/n*/audit_*.csv'))
    for file in sorted(files):
        checks = rows(file)
        name = checks[0]['name']
        record = {k:checks[0][k] for k in ('name','tag','source','strength')}
        record.update(K=len(checks),accepted=sum(int(r['accepted']) for r in checks),
                      train_max=max(float(r['max_error']) for r in checks if r['max_error']),
                      secant=max(float(r['max_secant']) for r in checks if r['max_secant']))
        if name=='lorenz':
            flow = (file.parent if record['tag'].startswith('replay') else file.parent.parent)/'flow.csv'
            if flow.exists():
                vals = [r for r in rows(flow) if r['tag']==record['tag']]
                record.update({k:vals[0][k] for k in ('soft','hard','soft_w1','hard_w1')})
                record.update(both=sum(int(r['both_ok']) for r in vals),
                              switches=sum(int(r['switches']) for r in vals),
                              worst=max(float(r['worst_error']) for r in vals))
        else:
            geom = file.parent/f'{name}_128_0.5.csv'
            if geom.exists():
                obs, = rows(geom)
                record.update({k:obs[k] for k in ('soft','hard','support_max','seam_gap_median',
                                                'seam_c1_median','seam_overlap')})
            disk = file.parent/f'disk_{name}_256_0.5.csv'
            if disk.exists():
                record['pl_passed'] = sum(int(r['pl_pass']) for r in rows(disk))
        (extensions if record['tag'].startswith('extend') else risk).append(record)
    if risk:
        table(dest/'risk.csv',risk)
    if extensions:
        table(dest/'extension.csv',extensions)


def gather(root,dest,replicates,feature_controls=False):
    dest.mkdir(parents=True,exist_ok=True)
    def save(path,records):
        table(path,list(label_mixtures(records,feature_controls)))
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
        save(dest/(name+'.csv'),records)
    field = []
    # 汇总历史输出时保留原标识，同一张表不混用两种 FHN 轨迹。
    transfer = root/'pde_transfer'
    fhn = 'fhn'
    if not any(transfer.glob('*/fhn_scores.csv')) and (transfer/'uniform/fhn_stable_scores.csv').is_file():
        fhn = 'fhn_stable'
    for tag in ['uniform','chart_cal','aligned','aligned_cal']:
        for name in ['ks','lo','cylinder',fhn]:
            path = root/'pde_transfer'/tag/f'{name}_scores.csv'
            if tag=='uniform' or path.is_file():
                field.extend(dict(run=tag,**r) for r in rows(path))
    save(dest/'fields.csv',field)
    table(dest/'field_probe.csv',rows(root/'field_probe.csv'))
    bounds,radial,inverse,edges = [],[],[],[]
    repeated = [f'{p}{s}' for p in ('mdft','edft') for s in (1,2,3)]
    extra = sorted(f.name for pat in ('unified*','fine[0-9]*','check[0-9]*','probe[0-9]*','matched*')
                   for f in root.glob(pat) if f.is_dir())
    for tag in ['cvel']+(repeated if replicates else [])+extra:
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
        save(dest/'edge_models.csv',checked)
    ranks = list(tangent_results(root/'jobs'))
    if ranks:
        table(dest/'tangent.csv',ranks)
    for folder in ('applicability','edge_cover','coverage'):
        values = [r for f in sorted((root/folder).glob('*.csv')) for r in rows(f)]
        if values:
            table(dest/(folder+'.csv'),values)
    flow = root/'lorenz_cal.csv'
    save(dest/'lorenz.csv',rows(flow if flow.is_file() else root/'lorenz.csv'))
    series = []
    for path in sorted((root/'real_check'/'uniform').glob('*/scores.csv')):
        series.extend(rows(path))
    save(dest/'series.csv',series)
    extra = []
    for path in sorted((root/'real_refine'/'keep').glob('*/scores.csv')):
        extra.extend(rows(path))
    if extra:
        save(dest/'series_refine.csv',extra)
    for folder in ('admission','bridges'):
        values = [r for f in sorted((root/folder).rglob('*.csv')) for r in rows(f)]
        if values:
            table(dest/(folder+'.csv'),values)
    values = [r for f in sorted(root.glob('*dft*/analytic.csv')) for r in rows(f)]
    if values:
        table(dest/'analytic.csv',values)
    supplementary(root,dest)
    extension = []
    for method in ('tc','tg','ac','ag'):
        for name in NAMES:
            path = root/method/f'{name}_128_0.5.csv'
            if path.exists():
                r = rows(path)[0]
                row = dict(tag=method,name=name,hard=r['hard'],soft=r['soft'],maximum=r['hard_max'],
                           gap_median=r['seam_gap_median'],c1_median=r['seam_c1_median'],
                           gap_max=r['seam_gap_max'],c1_p95=r['seam_c1_p95'],
                           cycle_jac_p95=r['seam_cycle_jac_p95'],
                           both_fraction=r['seam_overlap'])
                path = root/method/f'disk_{name}_256_0.5.csv'
                if path.exists():
                    rec = rows(path)
                    row.update(domains=len(rec),pl_ok=sum(int(a['pl_pass']) for a in rec))
                extension.append(row)
        for path in sorted((root/'pde_transfer'/method).glob('*_reconstruction.csv')):
            for r in rows(path):
                extension.append(dict(tag=method,name=r['name'],hard=r['hard_nrmse'],soft=r['soft_nrmse'],
                                      gap_median=r['gap50'],both_ok=r['both_ok'],switches=r['switches'],
                                      worst_switch=r['worst_error']))
        path = root/('lorenz_tan.csv' if method.startswith('t') else f'lorenz_{method}.csv')
        if path.exists():
            rec = [r for r in rows(path) if r['tag']==method]
            if rec:
                extension.append(dict(tag=method,name='lorenz',hard=rec[0]['hard'],soft=rec[0]['soft'],
                                      both_ok=sum(int(r['both_ok']) for r in rec),
                                      switches=sum(int(r['switches']) for r in rec),
                                      worst_switch=max(float(r['worst_error']) for r in rec)))
    for family,filename in [('t','tangent_fit.csv'),('a','agreement.csv')]:
        subset = [r for r in extension if r['tag'].startswith(family)]
        if subset:
            save(dest/filename,subset)
    independent = []
    for path in sorted((root/'general').glob('*/*.csv')):
        for r in rows(path):
            r.setdefault('fit_seed',r['seed'])
            if r['model']=='v7':
                r['fit_seed'] = r['seed']
            r.setdefault('edge_aware',int(path.parent.name.startswith('edge')))
            r.setdefault('multiscale',int(path.parent.name.startswith('scale')))
            r.setdefault('nn',40)
            r['run'] = path.parent.name
            if r['model']=='atlas':
                for key,file in [('radial_failures','radial_'+r['name']+'_64_0.5.csv'),
                                 ('unresolved','inverse_'+r['name']+'_0.5.csv'),
                                 ('undecided','pair_bound_'+r['name']+'_64_0.5.csv')]:
                    f = path.parent/'refined'/file
                    if f.exists():
                        rec = rows(f)
                        r[key] = (sum(1-int(x['radial_pass']) for x in rec)
                                  if key=='radial_failures' else rec[-1][key])
            if r['name']=='mobius':
                edge = path.parent/'refined'/'strip_edge_mobius_128_0.5.csv'
                if edge.exists() and r['model']=='atlas':
                    values = [x for x in rows(edge) if x['domain']=='U']
                    r['edge_passed'] = sum(int(x['edge_pass'] or 0) for x in values)
            independent.append(r)
    if independent:
        save(dest/'independent.csv',independent)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--replicates',action='store_true')
    p.add_argument('--feature-controls',action='store_true',
                   help='Only for control archives that mixed the hidden features before decoding.')
    args = p.parse_args()
    gather(args.root,args.dest,args.replicates,args.feature_controls)
