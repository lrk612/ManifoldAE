"""Verify common candidate sets, frozen-expert bounds and exact paired controls."""
import argparse
from collections import defaultdict
from itertools import product
import math
from pathlib import Path

from arc_access_report import CASES,LORENZ,left_ids,search
from report import HERE,rows,table


TAGS = ('base','narrow','plain','guard','nearby','slope','joint')
FINAL = ('base','guard','slope')
FRESH = ('20270613','20270620')


def grid(data,fields,wanted):
    result = {tuple(r[k] for k in fields.split()):r for r in data}
    if len(result)!=len(data) or set(result)!=set(wanted):
        raise ValueError(f'Wrong grid for {fields}.')
    return result


def paired(a,b):
    baseline = lambda records:[r for r in records if r.get('tag','base')=='base']
    if baseline(a)!=baseline(b):
        raise ValueError('Unpaired controls.')
    return a+[r for r in b if r.get('tag','base')!='base']


def changes(data,sources,orbits,tags):
    """Require each gate to see every root in the buffered screen, including new members."""
    expected = {}
    for (s,k),r in sources.items():
        if int(r['roots']):
            expected[s,'hermite',str(k)] = int(r['roots'])
    if orbits:
        log = grid(orbits,'split expert',((s,str(k)) for s,k in sources if s!='train'))
        for (s,k),r in log.items():
            n = int(r['roots'])
            if not 0<=n<=int(r['converged'])<=int(r['starts'])==int(sources[s,int(k)]['roots']):
                raise ValueError('Inconsistent ODE candidate counts.')
            if n:
                if not (float(r['code_gap_max'])<1.e-10 and float(r['decoded_max'])<1.e-8
                        and float(r['distance_min'])>1.e-5):
                    raise ValueError('Unresolved continuous intersection.')
                expected[s,'ode',k] = n
    if tags==FINAL and orbits:
        expected = {key:n for key,n in expected.items() if key[1]=='ode'}
    index = grid(data,'split kind expert tag',((*k,t) for k in expected for t in tags))
    for (s,kind,k,t),r in index.items():
        old = index[s,kind,k,'base']
        n = int(r['total'])
        if n!=expected[s,kind,k]:
            raise ValueError('Changed candidate universe.')
        for key,added,removed in [('inside','added','removed'),('owned','new_top','lost_top')]:
            a,b,c,d = map(int,(r[key],old[key],r[added],r[removed]))
            if not (a==b+c-d and 0<=d<=b<=n-c and 0<=c<=a):
                raise ValueError('Unpaired collision counts.')
            if kind=='hermite' and b!=int(sources[s,int(k)][key]):
                raise ValueError('Search and evaluation disagree.')
        if not (0<=int(r['accurate'])<=int(r['owned'])<=int(r['inside'])
                and 0<=int(r['top_far'])<=int(r['far'])<=int(r['inside'])):
            raise ValueError('Invalid crossing subset.')
    return index


def aggregate(index,bounds,tags,splits,lorenz):
    main = {key:r for key,r in index.items() if key[1]==(
            'ode' if lorenz and key[0]!='train' else 'hermite')}
    matched = grid(bounds,'split expert tag subset',
                   ((s,k,t,g) for (s,kind,k,t),r in main.items()
                    if int(main[s,kind,k,'base']['inside']) for g in ('all','top','far')))
    for (s,k,t,g),r in matched.items():
        kind = 'ode' if lorenz and s!='train' else 'hermite'
        old = main[s,kind,k,'base']
        n = int(r['n'])
        if n!=int(old[dict(all='inside',top='owned',far='far')[g]]):
            raise ValueError('Wrong obstruction reference.')
        if (g=='all' and r['removed']!=main[s,kind,k,t]['removed']) or not (
                0<=int(r['locked'])<=int(r['unfit'])<=n and
                0<=int(r['never'])<=int(r['unfit']) and
                0<=int(r['both'])<=int(r['accurate'])<=int(r['removed'])<=n-int(r['locked'])
                and int(r['accurate'])<=n-int(r['unfit'])):
            raise ValueError('Violated a frozen-expert lower bound.')
    for s,t in product(splits,tags):
        a = [r for (x,_,_,v),r in main.items() if x==s and v==t]
        b = [r for (x,_,v,g),r in matched.items() if x==s and v==t and g=='all']
        def totals(terms,keys):
            return {key:sum(int(r[key]) for r in terms) for key in keys.split()}
        yield dict(split=s,tag=t,kind='ode' if lorenz and s!='train' else 'hermite',
                   **totals(a,'inside owned added removed new_top lost_top accurate far top_far'),
                   **totals(b,'n locked unfit never'),resolved=sum(int(r['both']) for r in b))


def verify_scores(score,splits,tags,K):
    grid(score,'split tag',product(splits,tags))
    for r in score:
        points,edges = dict(standard=(1313,1312),bursts=(8988,8560)).get(r['split'],(20000,19990))
        if not (int(r['d'])==2 and int(r['K'])==K and int(r['points'])==points
                and int(r['edges'])==edges and int(r['fixed'])>=int(r['retained'])
                and int(r['retained'])+int(r['added'])==int(r['switches'])
                and int(r['both'])+int(r['fail'])==int(r['switches'])
                and 2*(int(r['switches'])-int(r['interrupted']))==int(r['tie'])
                and int(r['overlap'])==int(r['support'])-points
                and 0<=int(r['tie_fail'])<=int(r['tie']) and int(r['shared_fail'])<=int(r['shared'])
                and max(float(r[q]) for q in ('soft_check','noisy_check'))<1.e-5):
            raise ValueError('Inconsistent switch or inference checks.')


def collect(root,dest):
    tables = defaultdict(list)
    for case,K in CASES.items():
        def get(job,key):
            return rows(root/('study'+job)/case/(str(key)+'.csv'))
        def add(name,data):
            tables[name].extend(dict(case=case,**r) for r in data)
        lorenz = case.startswith('l')
        splits = LORENZ if lorenz else ('standard','bursts')
        all_splits = ('train',*splits)
        fine = { (r['split'],int(r['expert'])):r for r in rows(dest/'arc_search.csv')
                if r['case']==case and r['parts']=='4'}
        fit = get('GT','fit')+get('GX','fit')
        grid(fit,'tag',product(TAGS[1:]))
        count = sum(int(r['inside']) for (s,k),r in fine.items() if s=='train')
        if not all(0<=int(r['kernels'])<=int(r['targets'])<=int(r['roots'])==count for r in fit):
            raise ValueError('Training population mismatch.')
        add('fit',fit)
        data = paired(get('GV','changes')+get('GU','changes'),get('GZ','changes')+get('GY','changes'))
        log = paired(get('GU','orbits'),get('GY','orbits')) if lorenz else []
        index = changes(data,fine,log,TAGS)
        limits = get('HB','bounds')+get('HC','bounds')
        add('gates',aggregate(index,limits,TAGS,all_splits,lorenz))
        add('changes',data)
        add('bounds',limits)
        add('orbits',log)
        pieces = get('HB','pieces')+get('HC','pieces')
        grid(pieces,'split tag role degree expert',product(
             all_splits,TAGS,('owner','support'),('8','24'),map(str,range(K))))
        if any(not 0<=int(r['pieces'])<=int(r['points']) or
               not 0<=int(r['outside'])<=int(r['points']) for r in pieces):
            raise ValueError('Invalid connected component counts.')
        add('pieces',pieces)
        score = paired(get('GU','scores'),get('GY','scores'))
        verify_scores(score,splits,TAGS,K)
        add('scores',score)
        for seed in range(9401,9405):
            batch = paired(get('GW',seed),get('HA',seed))
            grid(batch,'seed tag',product([str(seed)],TAGS))
            if any(not 0<=float(r[k])<math.inf for r in batch for k in ('soft_w1','hard_w1')):
                raise ValueError('Invalid generation score.')
            add('draws',batch)
        layout = (dict.fromkeys(('20270530',*FRESH),left_ids((10,2000))) if lorenz else
                  dict(standard=left_ids((1,1313)),bursts=left_ids((428,21))))
        dense = search(root/'studyHD'/case,layout,K,8)
        add('fine_search',dense.values())
        log = get('HE','orbits') if lorenz else []
        add('fine_orbits',log)
        data = get('HE','changes')
        for r in data:
            r['kind'] = 'ode' if lorenz else 'hermite'
        index = changes(data,dense,log,FINAL)
        limits = get('HE','bounds')
        add('fine_gates',aggregate(index,limits,FINAL,layout,lorenz))
        add('fine_changes',data)
        add('fine_bounds',limits)
        if lorenz:
            score = get('HE','scores')
            verify_scores(score,FRESH,FINAL,K)
            add('fine_scores',score)
    for name,data in tables.items():
        table(dest/f'arc_{name}.csv',data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
