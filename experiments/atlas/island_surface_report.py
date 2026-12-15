"""Validate the surface CSVs without loading checkpoints or fitting models."""
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path

from origin_report import DRAWS,MODES,SEEDS,check,exactly,shared,take
from report import table

SURFACES = ('klein','torus','sphere','mobius')
ARMS = ('difference','continue','axis','quarter')
TRANSFER = ('continue','axis','island')
GRIDS = {'mesh':192,'scan':256}
HARD = ('hard','hard_max','hard_ok')
METRICS = HARD+('soft','soft_max','soft_ok')


def index(batch,fields,expected,where):
    result = {tuple(r.get(k,'') for k in fields):r for r in batch}
    check(len(result)==len(batch) and set(result)==set(expected),(where,fields))
    return result


def training(folder,key,out):
    screen = take(folder/'screen.csv')
    exactly(screen,'expert',map(str,range(4)),folder)
    selected = added = points = 0
    for r in screen:
        n,c,e = int(r['points']),int(r['conflicts']),int(r.get('extra') or 0)
        check(0<=n<=5000 and min(c,e)>=0 and c*e==0 and c+e<=n*(n-1)//2,folder)
        points += n
        selected += int(c+e>0)
        added += int(e>0)
        out['screen'].append(dict(**key,**r))
    batch = take(folder/'training.csv',**key,selected=selected,added=added,initial_steps=6000,
                 steps=3000,batch=128)
    exactly(batch,'arm',ARMS if selected else ARMS[:1],folder)
    fits = {r['arm']:r for r in batch}
    shared(batch,('observations','gate_steps'),folder)
    check(int(batch[0]['gate_steps']) in (0,3000),folder)
    # The training loss includes equality at the half-logit threshold. The split
    # screen uses an open band, so its count can only be smaller.
    check(5000<=points<=int(fits['difference']['candidates'])<=20000,folder)
    for arm,r in fits.items():
        split = arm in ('axis','quarter')
        check(int(r['k'])==4+selected*split and int(r['head_steps'])==2000*split,folder)
    if selected:
        shared([fits['difference'],fits['continue']],('gate','graph','edges','candidates'),folder)
    out['training'].extend(batch)
    return fits


def geometry(folder,key,fits,out):
    data = take(folder/'geometry.csv',**key,scan_points=65536)
    geo = index(data,('arm','grid'),product(fits,('96','192')),folder)
    charts = take(folder/'charts.csv',**key)
    groups = defaultdict(list)
    for r in charts:
        groups[r['arm'],r['grid'],r['domain']].append(r)
    check(set(groups)==set(product(fits,('96','192'),'AU')),folder)
    for (arm,n),r in geo.items():
        size,k = int(n)**2,int(fits[arm]['k'])
        check(int(r['allocated'])==k and int(r['mesh_points'])==int(r['A_vertices'])==size,folder)
        overlap,covered,double = (int(r['U_'+f+'_points']) for f in ('overlap','covered','double_ok'))
        check(0<=double<=min(overlap,covered)<=max(overlap,covered)<=size,folder)
        check(overlap<=int(r['U_vertices'])-size<=(k-1)*overlap,folder)
        for domain in 'AU':
            prefix = domain+'_'
            batch = groups[arm,n,domain]
            ids = {int(c['expert']) for c in batch}
            check(len(ids)==len(batch)==int(r[prefix+'active']) and ids<=set(range(k)),folder)
            check(len(ids)+int(r[prefix+'inactive'])==k,folder)
            for field in ('vertices','simplices','components','outside_largest','overlap_pairs','over10'):
                check(sum(int(c[field]) for c in batch)==int(r[prefix+field]),(folder,arm,n,domain,field))
            check(sum(int(c['components'])>1 for c in batch)==int(r[prefix+'disconnected']),folder)
            check(max(float(c['distance']) for c in batch)==float(r[prefix+'distance']),folder)
            check(int(r[prefix+'overlap_pairs'])<=int(r[prefix+'pair_opportunities']),folder)
            for c in batch:
                count,far,d = int(c['overlap_pairs']),int(c['over10']),float(c['distance'])
                check(0<=far<=count and (far>0)==(d>.1) and (count==0)==(d==0),folder)
                check(1<=int(c['components'])<=int(c['vertices'])<=size,folder)
    out['geometry'].extend(data)
    out['charts'].extend(charts)
    return geo,groups


def roots(folder,key,fits,groups,out):
    data = take(folder/'roots.csv',name=key['name'],mode=key['mode'],seed=key['seed'],grid=192)
    shared(data,('limit','radius'),folder)
    expected = {}
    for arm,domain in product(fits,'AU'):
        hit = {c['expert']:c for c in groups[arm,'192',domain] if int(c['overlap_pairs'])}
        for expert,c in (hit or {'':None}).items():
            expected[arm,domain,expert] = c
    items = index(data,('arm','domain','expert'),expected,folder)
    for label,r in items.items():
        c = expected[label]
        attempts,tried,solved = (int(r[k]) for k in ('attempts','tried_pairs','solved_pairs'))
        if c is None:
            check(r['status']=='no_overlap' and attempts==tried==solved==0 and
                  r['overlap_pairs']==r['confirmed']==r['over10']=='0',folder)
            continue
        check(c['overlap_pairs']==r['overlap_pairs'] and
              isclose(float(r['pl_max']),float(c['distance']),rel_tol=1.e-8,abs_tol=1.e-10),folder)
        check(1<=int(r['rank'])<=tried<=int(c['overlap_pairs']) and 0<=solved<=tried and
              tried<=attempts<=min(int(r['limit']),2*tried),folder)
        valid = (min(float(r['margin0']),float(r['margin1']))>(0 if r['domain']=='A' else -.5)
                 and float(r['distance'])>1.e-6)
        confirmed = valid and float(r['z_distance'])<1.e-10
        check(int(r['valid'])==valid and int(r['confirmed'])==confirmed==(solved>0) and
              r['status']==('confirmed' if confirmed else 'unresolved') and
              int(r['over10'])==(confirmed and float(r['distance'])>.1),folder)
    for arm in fits:
        batch = [r for r in data if r['arm']==arm]
        hits = [float(r['distance']) for r in batch if int(r['confirmed'])]
        worst = [float(r['distance']) for r in batch if int(r['worst_arm'])]
        check(worst==([max(hits)] if hits else []),(folder,arm))
    out['roots'].extend(data)


def reuse_check(idx,fits,folder):
    # Evaluation compares state_dict tensors before copying rows. The CSV records
    # that decision, not the full weights. Check all copied values and gate hashes.
    aliases = {}
    for (arm,*rest),r in idx.items():
        src = r['reuse']
        check(aliases.setdefault(arm,src)==src and int(r['triggered'])==(len(fits)>1),folder)
        if arm not in fits:
            check(src=='difference',folder)
        elif src:
            check((arm,src)==('quarter','axis'),folder)
            shared([fits[src],fits[arm]],('gate','graph','edges','candidates','k'),folder)
        if src:
            check(dict(r,arm=src,reuse='')==idx[(src,*rest)],(folder,arm,'reuse'))
    return aliases


def reconstruction(folder,key,fits,geo,out,reference=None):
    data = take(folder/'reconstruction.csv',**key)
    arms,kinds = (ARMS,GRIDS) if reference is None else (TRANSFER,('scan',))
    if reference is not None:
        for r in data:
            r.setdefault('sample_set','scan')
            r.setdefault('grid','256')
        shared([*data,*[r for r in reference if r['sample_set']=='scan']],('observations',),folder)
    idx = index(data,('arm','sample_set','policy'),product(arms,kinds,('raw','timed')),folder)
    aliases = reuse_check(idx,fits,folder) if reference is None else {}
    for arm,kind in product(arms,kinds):
        raw,timed = idx[arm,kind,'raw'],idx[arm,kind,'timed']
        shared([raw,timed],(*HARD,'observations'),folder)
        size = GRIDS[kind]**2
        for r in (raw,timed):
            check(int(r['grid'])==GRIDS[kind] and int(r['n'])==size,folder)
            for metric in ('hard','soft'):
                count = float(r[metric+'_ok'])*size
                check(0<=float(r[metric])<=float(r[metric+'_max']) and
                      0<=count<=size and abs(count-round(count))<1.e-7,folder)
        ref = arm if arm in fits else 'difference'
        if kind=='scan':
            for grid in ('96','192'):
                for field in METRICS:
                    check(isclose(float(raw[field]),float(geo[ref,grid][field]),
                                  rel_tol=1.e-9,abs_tol=1.e-12),(folder,arm,grid,field))
        else:
            # A successful Top1 chart covers its mesh vertex. Any additional
            # coverage must come from a vertex with at least two candidates.
            g = geo[ref,'192']
            extra = int(g['U_covered_points'])-round(float(raw['hard_ok'])*size)
            check(0<=extra<=int(g['U_overlap_points']),(folder,arm,'mesh coverage'))
    out['reconstruction'].extend(data)
    return aliases


def samples(folder,key,fits,aliases,out,reference=None):
    data = take(folder/'samples.csv',name=key['name'],seed=key['seed'],data_seed=1,
                policy='timed',n=5000,steps=100,recalibrated=1)
    arms = ARMS if reference is None else TRANSFER
    idx = index(data,('arm','draw','mode'),product(arms,map(str,DRAWS),('soft','hard')),folder)
    if reference is None:
        check(reuse_check(idx,fits,folder)==aliases,folder)
    else:
        base = {(r['draw'],r['mode']):r for r in reference if r['arm']==fits['continue']['source_arm']}
        for (arm,d,m),r in idx.items():
            ref = base[d,m]
            shared([ref,r],('initial','switch','n','steps','policy'),folder)
            check(int(r['parameters'])-int(ref['parameters'])==
                  int(fits[arm]['parameters'])-int(fits['continue']['parameters']),folder)
    shared(data,('switch',),folder)
    for arm in arms:
        shared([r for r in data if r['arm']==arm],('parameters','soft_delta','hard_delta'),folder)
    for r in data:
        check(0<float(r['switch'])<=.99 and int(r['parameters'])>0 and float(r['w1'])>=0 and
              all(0<=float(r[k])<1.e-5 for k in ('soft_delta','hard_delta')),folder)
    out['samples'].extend(data)


def surface_data(root):
    out = defaultdict(list)
    for name,mode,seed in product(SURFACES,MODES,SEEDS):
        folder = Path(root)/'islandSurface'/name/mode/f's{seed}'
        key = dict(name=name,mode=mode,seed=str(seed),data_seed='1')
        fits = training(folder,key,out)
        geo,groups = geometry(folder,key,fits,out)
        roots(folder,key,fits,groups,out)
        aliases = reconstruction(folder,key,fits,geo,out)
        if mode=='diffusion':
            samples(folder,key,fits,aliases,out)
    for name in SURFACES:
        shared([r for r in out['training'] if r['name']==name],('observations',),name)
        for kind in GRIDS:
            shared([r for r in out['reconstruction'] if r['name']==name and r['sample_set']==kind],
                   ('observations',),(name,kind))
    for d in DRAWS:
        shared([r for r in out['samples'] if int(r['draw'])==d],('initial',),d)
    check(len({r['initial'] for r in out['samples']})==len(DRAWS),'initial noise')
    return out


def write(out,dest,prefix):
    dest = Path(dest)
    dest.mkdir(parents=True,exist_ok=True)
    for kind,batch in out.items():
        table(dest/f'island_{prefix}_{kind}.csv',batch)
    return out


def collect(root,dest):
    return write(surface_data(root),dest,'surface')


def transfer_training(folder,key,parent,out):
    screen = take(folder/'screen.csv')
    k = int(parent['k'])
    exactly(screen,'expert',map(str,range(k)),folder)
    check(sum(int(r['owners']) for r in screen)==5000,folder)
    check(sum(int(r['candidates']) for r in screen)<=int(parent['candidates']),folder)
    source = dict(source='islandSurface',source_arm=parent['arm'])
    labels = []
    for r in screen:
        n,p,c,s = (int(r[f]) for f in ('owners','candidates','components','second'))
        check(0<=c<=n<=p<=5000 and (c==0)==(n==0),folder)
        check((c<2 and s==0) or (c>=2 and s>0 and 2*s+c-2<=n),folder)
        check(int(r['selected'])==(s>=16),folder)
        if s>=16:
            check(s<=int(r['positive'])<=p-s,folder)
            labels.append(int(r['expert']))
        else:
            check(not r.get('positive'),folder)
        out['screen'].append(dict(**key,**source,**r))
    if not labels:
        check(not any(p.name!='screen.csv' for p in folder.glob('*.csv')),folder)
        return {},[]
    count = len(labels)
    data = take(folder/'training.csv',**key,**source,selected=count,added=count,
                observations=parent['observations'],batch=128,steps=3000)
    exactly(data,'arm',TRANSFER,folder)
    fits = {r['arm']:r for r in data}
    shared([parent,fits['continue']],('gate','graph','edges','candidates','k'),folder)
    shared([fits['axis'],fits['island']],('k','parameters','branches','head_steps'),folder)
    check(int(fits['axis']['parameters'])>int(fits['continue']['parameters'])>0,folder)
    for arm,r in fits.items():
        branches = count if arm!='continue' else 0
        check(int(r['branches'])==branches and int(r['k'])==k+branches and
              int(r['head_steps'])==(2000 if branches else 0),folder)
    out['training'].extend(data)
    return fits,sorted(labels)


def lineage(groups,charts,parent,labels,folder):
    # Merging the child winners must recover the parent's Top1 counts. Candidate
    # vertices can be in both children and therefore must not be counted as lost.
    parents = list(range(int(parent['k'])))+labels
    for (arm,n,domain),batch in groups.items():
        ref = {int(r['expert']):int(r['vertices']) for r in charts
               if (r['arm'],r['grid'],r['domain'])==(parent['arm'],n,domain)}
        merged = defaultdict(int)
        for r in batch:
            merged[parents[int(r['expert'])]] += int(r['vertices'])
        check(merged.keys()==ref.keys(),(folder,arm,n,domain))
        for k,v in ref.items():
            double = domain=='U' and arm!='continue' and k in labels
            check(v<=merged[k]<=(2 if double else 1)*v,(folder,arm,n,domain,k))


def collect_transfer(root,dest):
    """Keep all screens and only the three actual descendants of each triggered cell."""
    base = surface_data(root)
    out = defaultdict(list)
    for name,mode,seed in product(SURFACES,MODES,SEEDS):
        folder = Path(root)/'islandTransfer'/name/mode/f's{seed}'
        key = dict(name=name,mode=mode,seed=str(seed),data_seed='1')
        def original(field):
            return [r for r in base[field] if r['name']==name and r['seed']==str(seed)
                    and (field=='samples' or r['mode']==mode)]
        parent = original('training')[-1]
        check(parent['arm']==('quarter' if int(parent['selected']) else 'difference'),folder)
        cell = defaultdict(list)
        fits,labels = transfer_training(folder,key,parent,cell)
        if fits:
            geo,groups = geometry(folder,key,fits,cell)
            lineage(groups,original('charts'),parent,labels,folder)
            roots(folder,key,fits,groups,cell)
            shared([*original('roots'),*cell['roots']],('radius','limit'),folder)
            reconstruction(folder,key,fits,geo,cell,original('reconstruction'))
            if mode=='diffusion':
                samples(folder,key,fits,None,cell,original('samples'))
            else:
                check(not (folder/'samples.csv').exists(),folder)
        for field,data in cell.items():
            out[field].extend(dict(r,source='islandSurface',source_arm=parent['arm']) for r in data)
    return write(out,dest,'transfer')
