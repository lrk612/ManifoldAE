"""Audit full training and holdout grids, including the repeated frozen reference."""
import argparse
from collections import defaultdict
import math
from pathlib import Path

from corridor_report import CASES,check_eval
from report import HERE,rows,table
from segment_report import FRESH,KS,LORENZ,indexed,read,require,same


SUBSETS = ('latent','observed','latent_random')
PROTECT = ('risk','uniform')
GROUPS = (('WB','WG',('WC','WD','WE','WF'),('refine','random','norm','side','observed')),
          ('WL','WM',('WN','WO','WP','WQ'),('uniform','keep','joint','wide')),
          ('WR','WS',('WU','WV','WW','WX'),('decoder','trust','inverse')))
LATE = ('20271201','20271208','20271215','20271222')
PAIRED = ('band','side','joint','trust')


def audit(root,c,add):
    tags = ('all','clock','clock_random','observed','observed_random','latent','latent_random')
    data = indexed(read(root,'WA',c,'audit'),('tag',),[(t,) for t in tags])
    base = data['all',]
    for (tag,),r in data.items():
        same(base,r,('roots','unique','cross_roots','near','near_hit','supported','supported_hit'))
        n,hit,across,cross = (int(r[k]) for k in ('n','hit','across','cross_hit'))
        require(0<=cross<=min(across,hit) and across+hit-cross<=n<=int(base['n']),'Invalid windows.')
        require(hit<=int(base['hit'])<=int(r['supported_hit'])<=int(r['near_hit'])<=int(r['unique'])
                <=int(r['roots']),'Inconsistent training root coverage.')
        if tag.endswith('_random'):
            same(data[tag[:-7],],r,('n','across'))
        add('audit',r)
    protect = indexed(read(root,'WK',c,'guards'),('tag',),[(t,) for t in PROTECT])
    for r in protect.values():
        require(r['total']==base['n'] and r['marked']==data['latent',]['n'] and
                0<=int(r['inside'])<=int(r['n'])==16384<=int(r['ordered'])<=int(r['total'])-int(r['marked'])
                and 0<=float(r['median'])<=float(r['p95']),'Invalid protection window pool.')
        add('guards',r)
    for (key,),r in indexed(read(root,'WR',c,'advice'),('subset',),[(s,) for s in SUBSETS]).items():
        p,t,q = (float(r[k]) for k in ('projection','cross','confidence'))
        require(0<=q<=t+1.e-9 and 0<=t<=p+1.e-9 and p<=1.+1.e-9 and
                0<=float(r['median'])<=1.+1.e-9 and r['n']==data[key,]['n'] and
                0<=int(r['weak'])<=int(r['n'])-int(r['stable'])<=int(r['n']),'Invalid projections.')
        add('advice',r)
    return data,protect


def check_shift(r):
    n,b,a,m,v,e,l,g,t = (int(r[k]) for k in
                          ('n','before','after','marked','remaining','eliminated','lost','new','adjacent'))
    require(b-l+g==a and 0<=l<=b and 0<=t<=min(l,g) and a<=int(r['roots']),
            'Incorrect training root accounting.')
    require(0<=e<=min(l,m) and m<=min(n,b) and m-e<=v<=min(n,a,m-e+g),
            'Incorrect accounting in marked windows.')


def training(root,c,add):
    screen,guard = audit(root,c,add)
    ref = {}
    for job,shift,_,modes in GROUPS:
        for kind,run in [('windows',job),('shift',shift)]:
            keys = SUBSETS+(PROTECT if kind=='windows' and job=='WL' else ())
            grid = [(t,s) for t in ('band',*modes) for s in keys]
            data = indexed(read(root,run,c,kind),('tag','subset'),grid)
            for key in grid:
                tag,s = key
                r = data[key]
                original = guard[s,] if s in PROTECT else screen[s,]
                require(r['n']==original['n'],'Different training window count.')
                if kind=='shift':
                    check_shift(r)
                    same(data[tag,'latent'],r,('roots','before','after','lost','new','adjacent'))
                    require(r['marked']==original['hit'] and r['before']==original['unique'],
                            'Different initial crossing set.')
                    if tag=='band':
                        require(r['roots']==original['roots'] and int(r['lost'])==int(r['new'])==0,
                                'Reference crossings changed.')
                else:
                    require(0<=int(r['flips'])<=int(r['n']),'Invalid number of sign reversals.')
                    if s in PROTECT and tag=='band':
                        require(int(r['flips'])==0,'Protective sample was already reversed.')
                if tag=='band':
                    if (kind,s) in ref:
                        same(ref[kind,s],r,ref[kind,s].keys())
                        continue
                    ref[kind,s] = r
                add(kind,r)


def evaluation(root,c,K,add):
    prior = {r['split']:r for r in rows(HERE/'results/ramp_readout.csv')
             if r['case']==c and r['tag']=='band'}
    ref = {}
    for _,_,jobs,modes in GROUPS:
        for i,job in enumerate(jobs[:1] if c=='ks' else jobs):
            splits = KS if c=='ks' else (LORENZ+FRESH+LATE)[2*i:2*i+2]
            grid = [(s,t) for s in splits for t in ('band',*modes)]
            data = indexed(read(root,job,c,'readout'),('split','tag'),grid)
            for split,tag in grid:
                r = data[split,tag]
                check_eval(r,K)
                require(int(r['parts'])==4 and 0<=int(r['owned_roots'])<=int(r['roots'])<=int(r['pool'])
                        and 0<=int(r['far_roots'])<=int(r['roots']),'Invalid active roots.')
                require(int(r['member_raw_lost'])==int(r['member_raw_gained'])==0,
                        'Raw chart support changed.')
                if tag=='band':
                    if split in ref:
                        same(ref[split],r,r.keys())
                        continue
                    source = prior[split]
                    same(source,r,[f for f in source if f!='case' and not f.startswith('member_')])
                    ref[split] = r
                else:
                    same(ref[split],r,('n','support','switches','brackets','valid','ordered_pairs',
                                       'ordered_triples','member_raw_before','member_raw_after'))
                add('readout',r)


def generation(root,c,K,add):
    prior = {r['seed']:r for r in rows(HERE/'results/ramp_samples.csv')
             if r['case']==c and r['tag']=='band'}
    for i,job in enumerate(('XA','XE','XF','XG','XH','XI','XJ','XK')):
        tags = PAIRED if i<4 else ('refine','decoder','inverse')
        grid = [(str(s+i%4),t) for s in (9501,9601) for t in tags]
        data = indexed(read(root,job,c,'samples'),('seed','tag'),grid)
        for seed,tag in grid:
            r = data[seed,tag]
            require(int(r['K'])==K and r['name']==('ks' if c=='ks' else 'lorenz')
                    and min(float(r[k]) for k in ('soft_w1','hard_w1'))>=0,'Invalid generation results.')
            if tag=='band':
                same(prior[seed],r,r.keys())
            add('samples',r)


def collect(root,dest):
    result = defaultdict(list)
    for c,K in CASES.items():
        def add(key,r):
            for field,v in r.items():
                if field not in ('name','tag','subset','split') and v!='':
                    require(math.isfinite(float(v)),f'Nonfinite {key} {field}.')
            result[key].append(dict(case=c,**r))
        training(root,c,add)
        evaluation(root,c,K,add)
        generation(root,c,K,add)
    dest.mkdir(parents=True,exist_ok=True)
    for key,records in result.items():
        table(dest/f'braid_{key}.csv',records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--dest',type=Path,default=HERE/'results')
    args = p.parse_args()
    collect(args.root,args.dest)
