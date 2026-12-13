"""Collect the small audit tables from a run. Never read model weights."""
import argparse
import csv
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


def gather(root,dest,replicates):
    dest.mkdir(parents=True,exist_ok=True)
    geometry,domains,sampling,compatibility = [],[],[],[]
    main = ['base','cvel']
    controls = ['v7short','v7wide','euclid','graph2','local','graph4']
    runs = ['ar1','ar2','ar3','mdft1','mdft2','mdft3'] if replicates else []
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
        if tag not in controls:
            m = 96 if tag.startswith('mdft') else 128
            compatibility.extend(rows(root/tag/f'compatibility_{m}_0.5.csv'))
    tags = main+['calibrated','stochastic','timescale','ar1','paired']
    if replicates:
        tags += ['mdft1','mdft2','mdft3','adapt1','adapt2','adapt3']
    for tag in tags:
        values = rows(root/tag/'generation.csv')
        assert {(r['system'],r['mode']) for r in values}=={(n,m) for n in NAMES for m in ('soft','hard')}
        sampling.extend(dict(tag=tag,**r) for r in values)
    for name,records in [('geometry',geometry),('domains',domains),('compatibility',compatibility),
                         ('generation',sampling)]:
        table(dest/(name+'.csv'),records)
    field = []
    for tag in ['uniform','chart_cal']:
        for name in ['ks','lo','cylinder','fhn_stable']:
            path = root/'pde_transfer'/tag/f'{name}_scores.csv'
            if tag=='uniform' or path.is_file():
                field.extend(rows(path))
    table(dest/'fields.csv',field)
    table(dest/'field_probe.csv',rows(root/'field_probe.csv'))
    bounds = []
    for tag in ['cvel']+(['mdft1','mdft2','mdft3'] if replicates else []):
        for name in NAMES[1:]:
            method = 'pairs' if name=='sphere' else 'pair_bound'
            path = root/tag/f'{method}_{name}_64_0.5.csv'
            if path.exists():
                bounds.extend(dict(tag=tag,method=method,**r) for r in rows(path))
    if bounds:
        table(dest/'pairs.csv',bounds)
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


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    p.add_argument('--replicates',action='store_true')
    args = p.parse_args()
    gather(args.root,args.dest,args.replicates)
