"""Check paired observation, capacity and geometry protocols before publishing tables."""
from collections import defaultdict
from itertools import product
import math

from report import HERE,rows,table
from slope_run import TAGS,JETS,jobs,stem
from span_report import check


def manifest(root):
    for tag in TAGS:
        expected = [stem(t) for t in jobs(tag)]
        actual = {p.parent.name for p in (root/tag).glob('*/*.csv')}
        check(len(expected)==len(actual) and set(expected)==actual,tag)


def same(r,t,fields):
    return all(r[k]==t[k] for k in fields.split())


def finite(r,fields):
    return all(0<=float(r[k])<math.inf for k in fields.split())


def control():
    paired = rows(HERE/'results/span_transfer_repairs.csv')
    paired.extend(r for r in rows(HERE/'results/span_inverse_training.csv') if r['update']=='anchor')
    support = defaultdict(dict)
    for r in paired:
        experts = support[r['stem']]
        check(r['expert'] not in experts,r['stem'])
        experts[r['expert']] = r
    return support


def training(root):
    support = control()
    out,weights,graphs = [],{},{}
    for tag in ('slopeFit','slopeJet'):
        for task in jobs(tag):
            arm = task[-1]
            name = stem(task[:-1])
            path = root/tag/stem(task)
            batch = rows(path/'training.csv')
            scope = support[name]
            check(len(scope)==len(batch)>0 and set(scope)=={r['expert'] for r in batch},path)
            w, = {r['weight'] for r in batch}
            check(len(bytes.fromhex(w))==32 and (name,arm) not in weights,path)
            weights[name,arm] = w
            for r in batch:
                t = scope[r['expert']]
                check(r['update']==arm and same(r,t,'stem name data_seed seed phase trial observations '
                        'points expert steps rms0 worst0'),path)
                check(r['steps']=='120' and int(r['calls'])>0 and
                      finite(r,'loss0 loss1 rms0 rms1 worst0 worst1 slope0 slope1') and
                      float(r['loss1'])<=float(r['loss0'])+1.e-10,path)
                check(int(r['edges'])>0 and graphs.setdefault((name,r['expert']),r['edges'])==r['edges'],path)
                gain = .2 if arm in JETS else .05
                for i in ('0','1'):
                    lower = float(r['rms'+i])**2+(gain*float(r['slope'+i]))**2
                    check(lower<=float(r['loss'+i])+1.e-12,path)
                out.append(dict(**r,gain=gain))
    check(set(support)=={a for a,b in weights},'models')
    return out,weights


def validate_mesh(batch,anchor):
    # Changing only the decoder cannot change pre-metric coordinates or partitions.
    keys = ('arm','domain','expert')
    expected = set(product(('prior','metric'),('A','U'),map(str,range(8))))
    check(len(batch)==32 and {tuple(r[k] for k in keys) for r in batch}==expected,'mesh')
    for gate in ('prior','metric'):
        first = next(t for t in batch if t['arm']==gate)
        for r in batch:
            if r['arm']!=gate:
                continue
            check(r['n']=='384' and r['vertices']==str(384**2) and
                  same(first,r,'soft hard covered double_ok overlap') and finite(r,'soft hard') and
                  0<=int(r['double_ok'])<=min(int(r['covered']),int(r['overlap'])) and
                  max(int(r['covered']),int(r['overlap']))<=384**2,r['stem'])
            if gate=='prior':
                prev = anchor[r['stem'],r['domain'],r['expert']]
                check(same(r,prev,'pieces cuts components euler boundaries split_links uncertain '
                           'degenerate folds contacts disk pl_pass reason overlap'),r['stem'])


def surfaces(root,weights):
    by_chart = {(r['stem'],r['domain'],r['expert']):r
                for r in rows(HERE/'results/span_inverse_summary.csv')
                if r['update']=='anchor' and r['n']=='384' and r['arm']=='prior'}
    out = defaultdict(list)
    for tag in ('slopeShape','slopeJShape'):
        for task in jobs(tag):
            path = root/tag/stem(task)
            name,arm = stem(task[:-1]),task[-1]
            info = by_chart[name,'A','0']
            groups = {}
            for part,n in [('summary',32),('fine',16),('fold',8),('coarse',1),('domains',4)]:
                batch = rows(path/(part+'.csv'))
                check(len(batch)==n and all(same(r,info,'stem name data_seed seed phase trial') and
                      r['update']==arm and r['weight']==weights[name,arm] for r in batch),(path,part))
                groups[part] = batch
                out[part].extend(dict(r,cohort=info['cohort']) for r in batch)
            validate_mesh(groups['summary'],by_chart)
            fine = groups['fine']
            ids = list(map(str,range(8)))
            check({(r['domain'],r['expert']) for r in fine}==set(product(('A','U'),ids)) and
                  all(r['grid']=='512' and finite(r,'flips zeros sigma_min') for r in fine),path)
            check({r['expert'] for r in groups['fold']}==set(ids) and
                  all(r['grid']=='384' and finite(r,'vertex_sigma_min probes brackets')
                      for r in groups['fold']),path)
            domains = groups['domains']
            check({(r['grid'],r['region']) for r in domains}==set(product(('96','192'),('band','tie'))),path)
            for r in domains:
                # The core and outer strip omit the middle of the overlap.
                check(0<=int(r['core_exit'])<=int(r['core']) and 0<=int(r['outer_exit'])<=int(r['outer'])
                      and int(r['core_exit'])+int(r['outer_exit'])<=int(r['outside'])<=int(r['checks']),path)
    return out


def projections(root,gate,examples):
    def identity(v):
        return tuple(v[k] for k in ('stem','expert','first','second'))
    old = {identity(r):r['point'] for r in examples if r['update']=='firm'}
    expected = {(identity(r),r['policy']):r for r in gate}
    results = []
    for t in jobs('slopePoint'):
        for r in rows(root/'slopePoint'/stem(t)/'summary.csv'):
            v = expected.pop((identity(r),r['policy']))
            check(r['stem']==stem(t) and old[identity(r)]==r['example'] and
                  same(r,v,'point left right original different shared accurate') and
                  max(float(r[k]) for k in ('point_delta','error_delta'))<=1.e-12 and
                  finite(r,'point_delta error_delta'),r['stem'])
            results.append(r)
    check(len(old)==18 and len(results)==54 and not expected,'paired physical inputs')
    return results


def collect(root=HERE/'out',dest=HERE/'results'):
    import slope_draw_report,slope_fixed_report,slope_flow_report,slope_pair_report
    import slope_bias_report,slope_example_report,slope_gate_report
    manifest(root)
    records,weights = training(root)
    out = dict(training=records,**surfaces(root,weights))
    for k,v in out.items():
        table(dest/f'slope_{k}.csv',v)
    for module in (slope_fixed_report,slope_flow_report,slope_pair_report,slope_draw_report):
        data = module.collect(root,dest)
        check(out.keys().isdisjoint(data.keys()),module.__name__)
        out.update(data)
    out.update(slope_bias_report.collect(root,dest,out['flow']))
    out.update(slope_example_report.collect(root,dest,out))
    out.update(slope_gate_report.collect(root,dest,out))
    out['points'] = projections(root,out['gate_fixed'],out['examples'])
    table(dest/'slope_points.csv',out['points'])
    for part in ('flow','pair','samples'):
        for v in out[part]:
            key = v['stem'],v['update']
            if key in weights:
                check(v['weight']==weights[key],(part,key))
    return out


if __name__=='__main__':
    collect()
