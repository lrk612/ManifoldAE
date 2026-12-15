"""One row per paired draw. Share archived controls across both decoder studies."""
from collections import defaultdict
from statistics import mean

from report import HERE,rows,table
from slope_run import jobs,stem
from span_report import check,paired


ID = ('name','data_seed','seed','phase','trial')
MODES = ('soft','hard')
DRAWS = ('20261129','9571','9572')
TAGS = {'slopeDraw':'slopeFit','slopeJDraw':'slopeJet'}


def references():
    """Index known metric digests separately from sampling outputs."""
    def read(name):
        return rows(HERE/'results'/(name+'.csv'))
    models = {}
    for r in read('echo_merge_branches'):
        if r['phase']=='diffusion' and r['name'] in ('klein','lorenz') and int(r['changed']):
            label = r['stem']
            check(label=='_'.join(r[k] for k in ID) and label not in models,label)
            models[label] = {k:r[k] for k in (*ID,'stem','observations','cohort','k')}
    fits,batches = defaultdict(list),defaultdict(list)
    for source in ('span_transfer','span_head_geometry','span_inverse_geometry',
                   'span_control_training','echo_branches'):
        for r in read(source):
            if source=='echo_branches':
                if r['name']!='klein' or r['stage']!='echoDraw':
                    continue
                r = dict(r,stem='_'.join(r[k] for k in ID),update='base')
            if r['stem'] in models:
                fits[r['stem'],r['update']].append(r)
    for source in ('span_apply_samples','span_samples','span_control_samples','echo_samples'):
        for r in read(source):
            if source=='echo_samples':
                if r['name']!='klein' or r['arm']!='tempered':
                    continue
                r = dict(r,stem='_'.join(r[k] for k in ID),update='base')
            # The two paired Klein buffer digests are aliases of head.
            if r['stem'] in models and r['update']!='buffer':
                batches[r['stem'],r['update']].append(r)
    return models,fits,batches


def support(training):
    return sorted((r['expert'],r['points'],r['steps']) for r in training)


def audit(meta,update,fit,batch,control,noise):
    label = meta['stem'],update
    check(fit and all(r['update']==update and all(r[k]==meta[k] for k in
          (*ID,'stem','observations')) for r in fit),('training',label))
    if meta['name']=='lorenz' and update in ('base','head','anchor'):
        check(sorted(r['test_seed'] for r in fit)==['451190','451195'],label)
    weights = {r['weight'] for r in fit}
    check(len(weights)==1 and weights=={r['weight'] for r in batch},('weight',label))
    paired(batch,control)
    check({(r['draw'],r['mode']) for r in batch}=={(d,m) for d in DRAWS for m in MODES},label)
    base = ('refined' if meta['name']=='lorenz' else 'stress') if update=='base' else update
    for r in batch:
        check(all(r[k]==meta[k] for k in ('name','data_seed','seed','trial')) and
              r.get('phase') in (None,'',meta['phase']) and r['base']==base and
              r['arm']=='tempered' and r['recalibrated']=='1' and r['learned']=='4096' and
              r['n']=='5000' and r['steps']=='100' and 0<float(r['switch'])<1 and
              float(r['soft_delta'])>=0 and float(r['hard_delta'])>=0,('readout',label))
        check(noise.setdefault(r['draw'],r['initial'])==r['initial'],('noise',label))


def collect(root,dest):
    models,fits,batches = references()
    sources = {}
    for label,meta in models.items():
        # No tempered base samples exist for the independent Klein witness.
        controls = {'decoder':'span_control_samples'}
        if meta['name']=='lorenz':
            controls.update(base='span_apply_samples',anchor='span_apply_samples')
        else:
            controls.update(head='span_samples',anchor='span_samples',patch='span_samples')
            if meta['cohort']=='paired':
                controls['base'] = 'echo_samples'
        sources.update({(label,u):s for u,s in controls.items()})
    check(set(sources)==set(batches),'archived sampling controls')
    for tag,trainer in TAGS.items():
        plan = list(jobs(tag))
        check({p.parent.name for p in (root/tag).glob('*/samples.csv')}==
              {stem(j) for j in plan},('sampling jobs',tag))
        for j in plan:
            label,update = '_'.join(j[2:-1]),j[-1]
            key = label,update
            check(label in models and key not in sources,key)
            sources[key] = tag
            batches[key] = rows(root/tag/stem(j)/'samples.csv')
            if update!='head':
                fit = rows(root/trainer/stem(j)/'training.csv')
                check(support(fit)==support(fits[label,'decoder']),('training support',key))
                fits[key] = fit
    out = dict(samples=[],generation=[])
    noise = {}
    for key,source in sources.items():
        label,update = key
        batch,meta = batches[key],models[label]
        audit(meta,update,fits[key],batch,batches[label,'decoder'],noise)
        info = dict(**meta,update=update,source=source,jet_cohort=int(meta['data_seed']=='1'))
        for k in ('base','arm','n','steps','switch','parameters','learned','weight','recalibrated'):
            info[k], = {v[k] for v in batch}
        for r in batch:
            out['samples'].append({**info,**{k:r[k] for k in
                                   ('mode','draw','initial','soft_delta','hard_delta','w1')}})
        stats = {m+'_w1':mean(float(v['w1']) for v in batch if v['mode']==m) for m in MODES}
        out['generation'].append({**info,**stats})
    check(len(set(noise.values()))==len(DRAWS),'independent draws')
    for name,group in out.items():
        table(dest/f'slope_{name}.csv',group)
    return out
