"""Check all paired switch decisions and fixed-support evaluations before aggregation."""
import argparse
from collections import defaultdict
from itertools import product
import math
from pathlib import Path

from braid_report import CASES,FRESH,KS,LATE,LORENZ,SUBSETS,check_eval,check_shift
from report import HERE,rows,table
from segment_report import indexed,read,require,same


GUARD = ('inverse','distill','frames','shared','alone','reserve','buffer')
REPLAY = ('forward','roll','forward_v','roll_v')
ROOM = ('room','equal','split','double')
SETS = [('YA','YF',('YB','YC','YD','YE'),'YG',('YH','YI','YJ','YK'),GUARD),
        ('YL','YR',('YN','YO','YP','YQ'),'YS',('YT','YU','YV','YW'),REPLAY),
        ('ZA','ZF',('ZB','ZC','ZD','ZE'),'ZG',('ZH','ZI','ZJ','ZK'),ROOM)]
STATES = ('ok','inaccurate','outside','both')
BASE = ('band','refine')
SEEDS = tuple(str(n+i) for n in (9501,9601) for i in range(4))


def previous(c,kind,keys,grid):
    records = [r for r in rows(HERE/f'results/braid_{kind}.csv') if r['case']==c]
    return indexed([r for r in records if tuple(r[k] for k in keys) in grid],keys,grid)


def check_states(r,old,new):
    """The original and updated marginal counts come from an independent evaluation."""
    same(new,r,('valid','failed','outside','inaccurate'))
    same(new,old,('valid',))
    a = [[int(r[f'{b}_to_{c}']) for c in STATES] for b in STATES]
    require(all(v>=0 for row in a for v in row),'Negative transitions.')
    for mat,row in [(a,old),(zip(*a),new)]:
        n = [sum(values) for values in mat]
        require(sum(n)==2*int(row['valid']) and sum(n[1:])==int(row['failed']) and
                n[1]+n[3]==int(row['inaccurate']) and n[2]+n[3]==int(row['outside']),
                'Paired directions disagree with independent contacts.')
    require(sum(a[0][1:])==int(r['added']) and sum(v[0] for v in a[1:])==int(r['recovered']),
            'Incorrect paired repairs.')
    if r['reference']==r['tag']:
        require(not any(a[i][j] for i,j in product(range(4),repeat=2) if i!=j),'Changed reference.')


def geometry(root,c,K,save):
    splits = KS if c=='ks' else LORENZ+FRESH+LATE
    ref = previous(c,'readout',('split','tag'),set(product(splits,BASE+('inverse',))))
    for key in product(splits,BASE):
        save('readout',ref[key])
    for _,_,jobs,trace,_,modes in SETS:
        for i,job in enumerate(jobs[:1] if c=='ks' else jobs):
            group = splits if c=='ks' else splits[2*i:2*i+2]
            grid = list(product(group,('band',*modes)))
            data = indexed(read(root,job,c,'readout'),('split','tag'),grid)
            for key in grid:
                s,t = key
                r = data[key]
                check_eval(r,K)
                same(ref[s,'band'],r,('parts','support','switches','n','brackets','valid','ordered_pairs',
                                      'ordered_triples','member_raw_before','member_raw_after'))
                require(int(r['member_raw_gained'])==int(r['member_raw_lost'])==0,'Changed chart domain.')
                require(0<=int(r['owned_roots'])<=int(r['roots'])<=int(r['pool']) and
                        0<=int(r['far_roots'])<=int(r['roots']),'Invalid crossing search.')
                if key in ref:
                    same(ref[key],r,r.keys())
                if t!='band':
                    ref[key] = r
                    save('readout',r)
        against = BASE+('inverse',) if modes==GUARD else BASE
        grid = list(product(splits,against,BASE+modes))
        data = indexed(read(root,trace,c,'trace'),('split','reference','tag'),grid)
        for s,b,t in grid:
            r = data[s,b,t]
            check_states(r,ref[s,b],ref[s,t])
            if modes==GUARD or t not in BASE:
                save('trace',r)


def training(root,c,save):
    support, = read(root,'YA',c,'support')
    for job in ('YL','ZA'):
        repeat, = read(root,job,c,'support')
        same(support,repeat,support.keys())
    require(int(support['switch'])==2*int(support['valid']) and
            int(support['brackets'])==int(support['valid'])+int(support['interrupted']),
            'Incorrect training contacts.')
    save('support',support)
    pool = previous(c,'advice',('subset',),set(product(SUBSETS)))
    for job,move,_,_,_,modes in SETS:
        advice = indexed(read(root,job,c,'advice'),('subset',),pool.keys())
        for key,r in advice.items():
            same(pool[key],r,r.keys())
        for kind,j in [('windows',job),('shift',move)]:
            prior = previous(c,kind,('tag','subset'),set(product(('band','inverse'),SUBSETS)))
            grid = list(product(('band',*modes),SUBSETS))
            data = indexed(read(root,j,c,kind),('tag','subset'),grid)
            for t,s in grid:
                r = data[t,s]
                require(r['n']==pool[s,]['n'],'Different training windows.')
                if (t,s) in prior:
                    same(prior[t,s],r,r.keys())
                if kind=='shift':
                    check_shift(r)
                    same(prior['band',s],r,('before','marked'))
                    same(data[t,'latent'],r,('roots','after','lost','new','adjacent'))
                else:
                    require(0<=int(r['flips'])<=int(r['n']),'Incorrect number of flips.')
                if t!='band' or modes==GUARD:
                    save(kind,r)


def generation(root,c,K,save):
    grid = list(product(SEEDS,BASE+('inverse',)))
    old = previous(c,'samples',('seed','tag'),set(grid))
    for key in grid:
        save('samples',old[key])
    for *_,jobs,modes in SETS:
        tags = modes[1:] if modes==GUARD else modes
        for i,job in enumerate(jobs):
            grid = list(product([str(n+i) for n in (9501,9601)],tags))
            data = indexed(read(root,job,c,'samples'),('seed','tag'),grid)
            for key in grid:
                r = data[key]
                require(int(r['K'])==K and r['name']==('ks' if c=='ks' else 'lorenz') and
                        min(float(r[f]) for f in ('soft_w1','hard_w1'))>=0,'Invalid generation.')
                save('samples',r)
    grid = list(product(('band','shared',*REPLAY),('forward','roll'),('0','1')))
    probe = indexed(read(root,'YL',c,'replay'),('tag','source','hard'),grid)
    for key in grid:
        r = probe[key]
        require(int(r['n'])==128*(89 if c=='ks' else 58),'Corrupted noise grid.')
        mse,velocity,tail = (float(r[f]) for f in ('mse','velocity','tail'))
        require(0<=mse<=velocity and 0<=tail<=mse*int(r['n'])/128+1.e-10,'Invalid drift.')
        if r['tag']=='band':
            require(mse<1.e-10,'Original model drift.')
        save('replay',r)


def surfaces(root,result):
    ref = {(r['name'],r['seed']):r for r in rows(HERE/'results/ramp_surface.csv') if r['tag']=='band'}
    prior = {(r['name'],r['seed']):r for r in rows(HERE/'results/pact_surface.csv') if r['tag']=='repair'}
    base = ('band','refine','alone','frames','reserve')
    modes = base+ROOM
    for name in ('circle','sphere','torus','mobius','klein'):
        for seed in ('1','4','5'):
            path = root/'studyYY'/seed/name
            metrics = indexed(rows(path/'metrics.csv'),('tag',),list(product(base)))
            stats = indexed(rows(path/'strength.csv'),('tag',),list(product(base[1:])))
            path = root/'studyZZ'/seed/name
            more = indexed(rows(path/'metrics.csv'),('tag',),list(product(('band',*ROOM))))
            same(metrics['band',],more['band',],metrics['band',].keys())
            metrics.update(more)
            stats.update(indexed(rows(path/'strength.csv'),('tag',),list(product(ROOM))))
            orig = ref[name,seed]
            for tag in modes:
                r = metrics[tag,]
                same(orig,r,('name','seed','K','d','overlap','support','test_pairs','ordered_pairs',
                             'ordered_triples','sites','n'))
                if tag=='band':
                    same(orig,r,r.keys())
                else:
                    train = prior[name,seed]
                    same(stats[tag,],dict(edges=train['edges'],valid=train['ties']),('edges','valid'))
                require(int(r['n'])==4096 and 0<=int(r['outside'])<=int(r['ordered_pairs']) and
                        max(float(r[k]) for k in ('soft_check','noisy_check'))<1.e-5 and
                        float(r['jvp_check'])<1.e-8,'Invalid surface support or mixture.')
                require(all(math.isfinite(float(v)) for k,v in r.items()
                            if k not in ('name','tag') and v!=''),'Nonfinite mesh metric.')
                result['surface'].append(r)


def collect(root,dest):
    result = defaultdict(list)
    for c,K in CASES.items():
        def save(key,r):
            for field,v in r.items():
                if field not in ('tag','case','split','reference','name','subset','source') and v!='':
                    require(math.isfinite(float(v)),f'Nonfinite {key} {field}.')
            require(r.get('case',c)==c,'Incorrect reference case.')
            result[key].append({'case':c,**r})
        training(root,c,save)
        geometry(root,c,K,save)
        generation(root,c,K,save)
    surfaces(root,result)
    grid = [(c,'1') for c in CASES]+list(product(('circle','sphere','torus','mobius','klein'),('1','4','5')))
    stats = indexed(read(root,'ZM','ks','identity'),('case','seed'),grid)
    for c,s in grid:
        r = stats[c,s]
        n,fixed,room,equal,out = (int(r[k]) for k in ('n','fixed','room','equal','outside'))
        require(0<=out<=room<=min(fixed,equal)<=max(fixed,equal)<=n and
                0<=int(r['identity'])<=n and 0<=float(r['identity_loss'])<.25,'Invalid identity test.')
        if c in CASES:
            old = next(t for t in result['support'] if t['case']==c)
            require(n==int(old['frame']) and out==int(old['frame_outside']),'Different overlap frames.')
        result['identity'].append(r)
    dest.mkdir(parents=True,exist_ok=True)
    for key,records in result.items():
        table(dest/f'hinge_{key}.csv',records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--dest',type=Path,default=HERE/'results')
    args = p.parse_args()
    collect(args.root,args.dest)
