"""Validate paired experiments before publishing the compact tables."""
from collections import defaultdict
import math
from statistics import mean

from report import HERE,rows,table
from span_run import TAGS,jobs,stem


def check(condition,context):
    if not condition:
        raise ValueError(f'Inconsistent experiment: {context}')


def archive(part,**options):
    return [v for v in rows(HERE/'results'/f'echo_{part}.csv')
            if all(v[key]==value for key,value in options.items())]


def paired(batch,ref):
    """Require the same budget, noise and switch time in each sampling pair."""
    keys = ('draw','mode','name','data_seed','seed','trial','initial','n','steps','switch','parameters')
    def signature(v):
        return tuple(v[k] for k in keys)
    check(len(batch)==len(ref)==len(set(map(signature,ref)))==6,'sampling repeats')
    check(set(map(signature,batch))==set(map(signature,ref)),'sampling protocol')
    for v in batch:
        check(float(v['soft_delta'])<1.e-8 and float(v['hard_delta'])<1.e-8 and
              0<=float(v['w1'])<math.inf,'paired expert readout')


def surface(root):
    out = defaultdict(list)
    models = archive('merge_branches',name='klein',phase='diffusion')
    for record in models:
        label = record['stem']
        ref = archive('merge_samples',stem=label)
        orig, = archive('merge_coarse',stem=label)
        for update in ('buffer','head','anchor','patch'):
            reuse = update=='buffer' or not int(record['changed'])
            if reuse:
                g,r,regions = ref,orig,archive('merge_domains',stem=label)
            else:
                path = root/'spanSample'/(label+'_'+update)
                r, = rows(path/'coarse.csv')
                regions = rows(path/'domains.csv')
                g = rows(path/'samples.csv')
                folder = (root/'spanHead'/label if update=='head' else
                          root/'spanInverse'/(label+'_'+update))
                check({v['weight'] for v in g}=={v['weight'] for v in rows(folder/'summary.csv')},
                      ('fitted model',label,update))
            paired(g,ref)
            check(len(regions)==4 and {(v['grid'],v['region']) for v in regions}==
                  {(n,u) for n in ('96','192') for u in ('band','tie')},label)
            for v in regions:
                if v['grid']=='96':
                    expected = int(r['ordered_pairs']) if v['region']=='band' else 2*int(r['seam_edges'])
                    check(int(v['checks'])==expected,(label,v))
            info = {k:record[k] for k in ('name','data_seed','seed','phase','trial','stem','cohort')}
            info.update(update=update,reused=int(reuse))
            out['domains'].extend({**v,**info} for v in regions)
            out['samples'].extend({**v,**info} for v in g)
            keep = {k:r[k] for k in orig if k not in ('base','reused','changed','head_changes') and k in r}
            stats = {m+'_w1':mean(float(v['w1']) for v in g if v['mode']==m) for m in ('soft','hard')}
            out['surface'].append({**info,**keep,**stats})
    return out


def transfer(root):
    out = defaultdict(list)
    identities = {}
    for r in archive('merge_branches',name='lorenz'):
        label = r['stem']
        meta = {k:r[k] for k in ('name','seed','data_seed','trial','phase','stem','observations')}
        folder = root/'spanTransfer'/label
        heads,repairs = rows(folder/'training.csv'),rows(folder/'repair.csv')
        check(len(heads)==int(r['k']) and {int(t['expert']) for t in heads}==set(range(len(heads))),label)
        active = {t['expert'] for t in heads if int(t['rounds'])}
        check(active=={t['expert'] for t in repairs} and len(repairs)==len(active),label)
        for t in heads:
            if t.get('drift'):
                check(0<=float(t['drift'])<=.01+1.e-10,label)
        for key,batch in [('transfer_heads',heads),('transfer_repairs',repairs)]:
            for t in batch:
                check(all(t[k]==a for k,a in meta.items()),label)
                out[key].append(t)
        old, = archive('holdout',data_seed=r['data_seed'],seed=r['seed'],mode=r['phase'],
                       test_seed='451190',arm='metric')
        data = rows(folder/'summary.csv')
        check(len(data)==6,label)
        for split in ('451190','451195'):
            group = [t for t in data if t['test_seed']==split]
            base, = [t for t in group if t['update']=='base']
            check({t['update'] for t in group}=={'base','head','anchor'},label)
            identity = identities.setdefault((split,r['data_seed']),base['trajectory'])
            for t in group:
                check(all(t[k]==a for k,a in meta.items()) and t['trajectory']==identity,label)
                check(int(t['edges'])==19990 and int(t['n'])==20000,label)
                check(int(t['after_bad'])==int(base['after_bad'])+int(t['damaged'])-int(t['rescued']),label)
                check(int(t['after_fail'])<=int(t['after_switches']) and
                      int(t['after_double_ok'])<=int(t['after_overlap']),label)
                for name in ('bad','switches','fail','inside','overlap','double_ok','covered'):
                    check(t['before_'+name]==base['after_'+name],(label,name))
                if split=='451190':
                    check(identity==old['observations'] and base['weight']==old['weight'],label)
                    for k in ('after_bad','after_fail','after_switches','after_covered','after_double_ok'):
                        check(base[k]==old[k],(label,k))
                out['transfer'].append(t)
    check(len(out['transfer'])==108,'transfer')
    return out


def application(root):
    import span_flow_report
    out = defaultdict(list)
    for label,(old,parents,radius) in span_flow_report.references().items():
        folder = root/'spanApply'/label
        ref, = rows(folder/'control.csv')
        src, = [v for v in rows(root/'spanTransfer'/label/'summary.csv')
                if v['test_seed']=='451190' and v['update']=='anchor']
        check(old['observations']==ref['observations']==src['trajectory'] and
              ref['weight']==src['weight'],label)
        for key in ('after_covered','after_bad','after_fail','after_switches','after_double_ok'):
            check(src[key]==ref[key],(label,key))
        batch,cases = span_flow_report.audit(folder,ref,parents,radius)
        check({v['states'] for v in batch}=={v['states'] for v in
              rows(root/'spanFlow'/label/'summary.csv')},label)
        out['apply'].extend(batch)
        out['apply_cases'].extend(cases)
        draws = rows(folder/'samples.csv')
        base = archive('samples',name='lorenz',arm='tempered',data_seed=old['data_seed'],seed=old['seed'])
        paired(draws,base)
        check({t['weight'] for t in draws}=={src['weight']},label)
        for update,group in [('base',base),('anchor',draws)]:
            out['apply_samples'].extend(dict(t,update=update,stem=label) for t in group)
    return out


def control(root,out):
    """Contrast a decoder-only fit with the paired coordinate and inverse update."""
    log = []
    comparisons = []
    tables = defaultdict(list)
    for item in jobs('spanControl',None):
        key = stem(item)
        folder = root/'spanControl'/key
        actual = rows(folder/'training.csv')
        klein = item[2]=='klein'
        training = out['inverse_training' if klein else 'transfer_repairs']
        ref = [v for v in training if v['stem']==key and (not klein or v['update']=='anchor')]
        def targets(g):
            return sorted((int(v['expert']),int(v['points']),int(v['steps']),v['observations']) for v in g)
        check(targets(actual)==targets(ref) and len(actual)>0,key)
        log.extend(actual)
        batch = rows(folder/'summary.csv')
        check(all(v['stem']==key and v['update']=='decoder' and
                  v['weight']==actual[0]['weight'] for v in batch),key)
        if actual[0]['phase']=='diffusion':
            gen = rows(root/'spanOnly'/key/'samples.csv')
            source = 'samples' if klein else 'apply_samples'
            base = 'head' if klein else 'base'
            paired(gen,[v for v in out[source] if v['stem']==key and v['update']==base])
            check({v['weight'] for v in gen}=={actual[0]['weight']},key)
            tables['control_samples'].extend(dict(t,stem=key,update='decoder') for t in gen)
        if klein:
            check(len(batch)==32 and len({(t['arm'],t['domain'],t['expert']) for t in batch})==32,key)
            tables['control_mesh'].extend(batch)
            continue
        check(len(batch)==2 and {v['test_seed'] for v in batch}=={'451190','451195'},key)
        for record in batch:
            factors = ('soft','hard','covered','bad','overlap','double_ok','inside','switches','fail')
            meta = {f:record[f] for f in ('stem','phase','data_seed','seed','test_seed','trajectory')}
            others = [t for t in out['transfer'] if t['stem']==key and t['test_seed']==record['test_seed']]
            check(len(others)==3 and all(t['trajectory']==meta['trajectory'] for t in others),key)
            for r in [*others,record]:
                scores = {f:r[f] if f in r else r['after_'+f] for f in factors}
                comparisons.append(dict(**meta,update=r['update'],**scores))
    check(len(comparisons)==144 and len(log)==136 and
          len(tables['control_samples'])==72,'decoder controls')
    tables.update(control_training=log,ablation=comparisons)
    return tables


def collect(root=HERE/'out',dest=HERE/'results'):
    import span_field_report
    import span_inverse_report
    import span_flow_report

    dest.mkdir(parents=True,exist_ok=True)
    for tag in TAGS:
        expected = {stem(job) for job in jobs(tag,'archive')}
        actual = {p.parent.name for p in (root/tag).glob('*/*.csv')}
        check(actual==expected,(tag,expected^actual))
    out = {**surface(root),**transfer(root),**application(root)}
    new = set(out)
    for module in (span_field_report,span_inverse_report,span_flow_report):
        extra = module.collect(root,dest)
        check(not (extra.keys() & out.keys()),module)
        out.update(extra)
    extra = control(root,out)
    out.update(extra)
    for key in sorted(new|extra.keys()):
        table(dest/f'span_{key}.csv',out[key])
    return out


if __name__=='__main__':
    collect()
