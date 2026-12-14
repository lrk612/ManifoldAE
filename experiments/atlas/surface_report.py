"""Check paired training metadata, independent geometry tests and LO response probes."""
import argparse
import math
from pathlib import Path

from report import HERE,rows,table


# Keep network size, choice of local frame and field explicit in every table.
CASES = dict(circle=2,lo=2,cylinder=2,sphere=4,torus=8,mobius=16,klein=8)
VARIANTS = [('trainP',256,'landmark',4),('trainP',256,'ambient',4),
            ('wideP',512,'landmark',4),('orthP',512,'ambient',4),
            ('frameP',512,'landmark',4),('degreeP',512,'landmark',2)]


def jobs():
    for group,count,field,degree in VARIANTS:
        for name,K in CASES.items():
            d = 1 if K==2 else 2
            repeat = group in ('trainP','wideP') and name=='lo' and field=='landmark'
            for seed in ([1,2,3] if repeat else [1]):
                tag = f'{group}/{name}{seed}{field[0]}{degree}'
                frame = 'iterative' if group in ('trainP','wideP') else 'orthogonal'
                yield dict(tag=tag,name=name,K=K,d=d,seed=seed,count=count,field=field,
                           degree=degree,frame=frame)


def inventory(root):
    import torch
    records = []
    for case in jobs():
        path = root/case['tag']/'model.pth'
        s = torch.load(path,map_location='cpu',weights_only=True)
        enc = s['enc']
        for k in ('name','d','K','seed','field','degree'):
            if case[k]!=s[k]:
                raise ValueError(f'Mismatched {k} in {path}')
        count,terms,dim = enc['curve'].shape
        if (count,terms,dim)!=(case['count'],math.comb(s['d']+s['degree'],s['degree']),64):
            raise ValueError('Unexpected polynomial basis.')
        if ('frame' in enc)!=(case['frame']=='orthogonal'):
            raise ValueError('Frame not paired.')
        if s['added']!=(1812 if s['name']=='lo' else 0):
            raise ValueError('Unexpected training extension.')
        if s['steps']!=4000 or s['noise']!=1500:
            raise ValueError('Unpaired optimization budget.')
        nbytes = sum(a.numel()*a.element_size() for k in ('enc','dec','moe','delta')
                     for a in s[k].values())
        records.append(dict(**case,training=s['n'],added=s['added'],floor=float(enc['floor']),
                            terms=terms,bytes_without_projection=nbytes,steps=s['steps'],noise=s['noise']))
    dest = root/'inventoryP.csv'
    if dest.exists():
        raise FileExistsError(dest)
    table(dest,records)


def collect(root,dest):
    data = {k:[] for k in ('models','scores','curves','routing','mesh','cells','layers','normal','path')}
    def add(key,meta,items):
        for r in items:
            if any(str(meta[k])!=r[k] for k in meta.keys()&r.keys()):
                raise ValueError(f'Unexpected change of labels in {key}.')
            data[key].append({**meta,**r})
    inventory_rows = rows(root/'inventoryP.csv')
    if [r['tag'] for r in inventory_rows]!=[q['tag'] for q in jobs()]:
        raise ValueError('Unexpected runs.')
    for case,info in zip(jobs(),inventory_rows):
        folder = root/case['tag']
        name = case['name']
        def read(key):
            return rows(folder/'check'/(key+'.csv'))
        choice, = [r for r in rows(folder/'frequency.csv') if int(r['chosen'])]
        sample, = read('sample')
        for k in ('soft_w1','hard_w1'):
            n = 192 if name in ('lo','cylinder') else 5000
            if (int(sample[k+'_finite'])==n)!=bool(sample[k]):
                raise ValueError('Expected W1 only for a complete sample.')
        add('models',case,[{**info,**choice,**sample}])
        scores = read('scores')
        if [r['split'] for r in scores]!=(['test','skipped','full'] if name=='lo' else ['test']):
            raise ValueError('Wrong splits.')
        if not all(float(r['soft_check'])<=5.e-5 for r in scores):
            raise ValueError('Soft prediction mismatch.')
        if not float(scores[0]['noisy_check'])<=5.e-5:
            raise ValueError('Noisy prediction mismatch.')
        add('scores',case,scores)
        if name=='lo':
            add('normal',dict(**case,anchor='sample',mode=case['tag'].split('/')[0]),read('normal'))
        if case['d']==1:
            cells = read('audit')
            rout, = read('routing')
            if len(cells)!=case['K'] or int(rout['soft_n'])!=int(scores[-1]['n']):
                raise ValueError('Missing chart or tangent checks.')
            add('curves',case,cells)
            add('routing',case,[rout])
        if name not in ('lo','cylinder'):
            mesh, = read('mesh')
            cells = read('cells')
            for domain in ('A','U'):
                passed = sum(int(r['pl_pass']) for r in cells if r['domain']==domain)
                if int(mesh[domain])!=passed:
                    raise ValueError('Inconsistent chart counts.')
            if int(mesh['soft_bad'])!=int(mesh['fixed_bad'])+int(mesh['added'])-int(mesh['removed']):
                raise ValueError('Soft product rule counts disagree.')
            add('mesh',case,[mesh])
            add('cells',case,cells)
            if case['d']==2:
                layer, = read('layers')
                if bool(layer.get('direct_hard'))!=(case['field']=='ambient'):
                    raise ValueError('Identity control requires an ambient target.')
                add('layers',case,[layer])
    for seed in (1,2,3):
        for group,anchor,expected in [('normalP','sample',2),('segmentP','segment',5)]:
            entries = rows(root/group/f'lo{seed}'/'normal.csv')
            if len(entries)!=expected or any(int(r['n'])!=2000 for r in entries):
                raise ValueError('Incomplete sensitivity check.')
            if any(int(r[k]) for r in entries for k in ('changed','zero_t','zero_step')):
                raise ValueError('A response lost its owner or scale.')
            add('normal',dict(name='lo',seed=seed,anchor=anchor),entries)
    path = rows(root/'traceP/path.csv')
    if len(path)!=72 or len({(r['tag'],r['anchor'],r['fraction']) for r in path})!=72:
        raise ValueError('Incomplete displacement trace.')
    for r in path:
        if r['fraction']=='1.0' and r['anchor']=='segment':
            q, = [a for a in data['normal'] if a['mode']==r['tag'].split('/')[0]
                  and str(a['seed'])==r['seed'] and a['anchor']=='segment']
            if not math.isclose(float(r['median']),float(q['zgap_steps_median']),abs_tol=1.e-6):
                raise ValueError('Projected displacements disagree.')
    data['path'] = path
    for key,records in data.items():
        table(dest/('surface_'+key+'.csv'),records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--inventory',action='store_true')
    cfg = p.parse_args()
    if cfg.inventory:
        inventory(cfg.root)
    else:
        collect(cfg.root,HERE/'results')
