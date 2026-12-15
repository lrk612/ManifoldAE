"""Reconcile unchanged crossings, paired directions, inverse errors and samples."""
import argparse
from collections import defaultdict
from itertools import product
import math
from pathlib import Path

from braid_report import CASES,FRESH,KS,LATE,LORENZ,check_eval
from hinge_report import SEEDS,check_states
from report import HERE,rows,table
from segment_report import indexed,read,require,same


PARENTS = ('refine','inverse','split','double')
STAGES = [('FA',PARENTS,('plain','guard')),('FB',('refine','double'),('one','four','both'))]
FIXED = ('parts','pool','roots','owned_roots','far_roots','root_max_distance','root_max_gap',
         'n','support','switches','brackets','valid','member_raw_before','member_raw_after',
         'ordered_pairs','ordered_triples')


def check_bounds(r):
    require(0<=int(r['owned_roots'])<=int(r['roots'])<=int(r['pool']),'Invalid root counts.')
    for key,n in [('root','roots'),('owned','owned_roots')]:
        b,e,d = [float(r[key+'_'+f+'_max']) for f in ('bound','error','decoded')]
        nb,ne = [int(r[key+'_'+f+'_bad']) for f in ('bound','error')]
        require(0<=nb<=ne<=int(r[n]) and 0<=b<=e+1.e-10 and d>=0,'Invalid endpoint bound.')
        require((b>.05)==bool(nb) and (e>.05)==bool(ne),'Incorrect threshold.')
    for k in ('bound_max','error_max','decoded_max','bound_bad','error_bad'):
        require(float(r['owned_'+k])<=float(r['root_'+k]),'Inconsistent Top1 subset.')
    radius = float(r['root_max_distance'])
    b = 2.*float(r['root_bound_max'])
    require(radius-float(r['root_decoded_max'])-1.e-10<=b<=radius+1.e-10,'Impossible separation.')


def baseline(c,kind,grid,fields):
    source = rows(HERE/f'results/hinge_{kind}.csv')
    return indexed([r for r in source if r['case']==c and r['tag'] in PARENTS],fields,grid)


def collect_case(root,c,K,save):
    splits = KS if c=='ks' else LORENZ+FRESH+LATE
    old = baseline(c,'readout',product(splits,PARENTS),('split','tag'))
    gen = baseline(c,'samples',product(SEEDS,PARENTS),('seed','tag'))
    for key in product(SEEDS,PARENTS):
        save('samples',gen[key])
    support, = [r for r in rows(HERE/'results/hinge_support.csv') if r['case']==c]
    retained = {}
    for study,parents,arms in STAGES:
        fits = tuple(a+'_'+b for a,b in product(parents,arms))
        tags = parents+fits
        ties = indexed(read(root,study+'A',c,'ties'),('parent',),product(parents))
        for t in parents:
            same(ties[t,],support,('switches','brackets','valid','interrupted','hidden','multi'))
        for i,suffix in enumerate('B' if c=='ks' else 'BCDE'):
            group = splits if c=='ks' else splits[2*i:2*i+2]
            grid = list(product(group,tags))
            data = indexed(read(root,study+suffix,c,'readout'),('split','tag'),grid)
            for s,t in grid:
                r = data[s,t]
                check_eval(r,K)
                check_bounds(r)
                p = t.split('_')[0]
                require(p==r['parent'] and float(r['all_soft'])<1.e-5,'Changed parent or Soft.')
                require(int(r['member_raw_lost'])==int(r['member_raw_gained'])==0,'Changed support.')
                same(old[s,p],r,FIXED)
                if p==t:
                    # The paired member counts now use the immediate parent as reference.
                    same(old[s,t],r,[f for f in old[s,t] if f!='case' and not f.startswith('member_')])
                if (s,t) in retained:
                    same(retained[s,t],r,r.keys())
                else:
                    retained[s,t] = r
                    save('readout',r)
            grid = list(product(group,parents,tags))
            changes = indexed(read(root,study+suffix,c,'trace'),('split','reference','tag'),grid)
            for s,a,t in grid:
                r = changes[s,a,t]
                check_states(r,data[s,a],data[s,t])
                if study=='FA' or t in fits:
                    save('trace',r)
        for i,suffix in enumerate('FGHI'):
            grid = list(product((str(9501+i),str(9601+i)),fits))
            data = indexed(read(root,study+suffix,c,'samples'),('seed','tag'),grid)
            for k in grid:
                r = data[k]
                require(r['name']==('ks' if c=='ks' else 'lorenz') and int(r['K'])==K
                        and min(float(r[f]) for f in ('soft_w1','hard_w1'))>=0,'Invalid generation.')
                save('samples',r)
    probe = tuple(p+s for p in ('refine','double') for s in ('','_plain','_guard','_one','_four','_both'))
    grid = list(product(probe,('0','1')))
    drift = indexed(read(root,'FBA',c,'drift'),('tag','hard'),grid)
    for k in grid:
        r = drift[k]
        require(int(r['steps'])==(89 if c=='ks' else 58) and int(r['n'])==256,'Different probes.')
        require(float(r['start'])==0 and min(float(r[f]) for f in ('last','p95','rms'))>=0,'Invalid path.')
        if k[0]=='refine':
            require(float(r['rms'])==0,'Changed reference path.')
        save('drift',r)


CORRECTIONS = ('point','relative','absolute','half')


def mining(root,c,save):
    base = {}
    for job,tags in [('FCA',('band','double')),('FCC',('band',*CORRECTIONS))]:
        grid = list(product(tags,('latent','observed','latent_random'),('0.0','0.01','0.05','0.1')))
        records = indexed(read(root,job,c,'mining'),('tag','subset','cutoff'),grid)
        for t,p,w in grid:
            r = records[t,p,w]
            n,m,hit,b,l,g = [int(r[f]) for f in ('roots','unique','hit','before','lost','gained')]
            require(0<=hit<=m<=n and 0<=l<=b and 0<=g<=m and b-l+g==m,'Bad mining counts.')
            same(r,records[t,'latent',w],('roots','unique','before','lost','gained','worst'))
            if job=='FCA' and t=='band':
                base[p,w] = r
            same(base[p,w],r,('before',))
            if job=='FCC' and t=='band':
                same(base[p,w],r,r.keys())
            else:
                save('mining',r)
    r, = read(root,'FCB',c,'initial')
    require(int(r['n'])==int(base['latent','0.0']['roots']) and float(r['energy'])>0,'Bad root bank.')
    require(all(abs(float(r[k])-1.)<.002 for k in ('absolute','half')),'Noncoincident decoding.')
    save('initial',r)
    for order in ('original','all_pairs'):
        grid = [(str(a),) for a in (0.,.01,.05,.1)]
        stages = indexed(read(root,'FCE',c,order),('cutoff',),grid)
        for w, in grid:
            r = stages[w,]
            old = base['latent',w]
            a = [int(r[k]) for k in ('n','near','member','aligned','flip') if k in r]
            require(a[0]==int(old['unique']) and min(a)>=0 and a==sorted(a,reverse=True),
                    'Failures in the alignment filter do not add up.')
            if order=='original':
                require(a[-1]==int(old['hit']),'Changed longitudinal filter.')
            save('filter',dict(order=order,**r))


def screen(root,c,K,save,retained):
    mining(root,c,save)
    degrees = read(root,'FCF',c,'degree')
    grid = list(product(('band','double',*CORRECTIONS),('0','1','3'),('0.0','0.05','0.1')))
    audit = indexed(degrees,('tag','pad','cutoff'),grid)
    for t,p,w in grid:
        r = audit[t,p,w]
        fields = ('n','full','inside','stable','degree','paired','nonzero','same')
        a = [int(r[k]) for k in fields]
        same(audit['band',p,w],r,fields[:5])
        require(a==sorted(a,reverse=True) and a[-1]>=0 and a[5]-a[6]==int(r['vanished']),
                'Invalid degree checks.')
        if t=='band':
            require(a[-1]==a[4],'Original winding changed.')
        save('degree',r)
    splits = KS if c=='ks' else LORENZ+FRESH+LATE
    tags = ('double',*CORRECTIONS)
    for i,suffix in enumerate('B' if c=='ks' else 'BCDE'):
        group = splits if c=='ks' else splits[2*i:2*i+2]
        grid = list(product(group,tags))
        data = indexed(read(root,'FD'+suffix,c,'readout'),('split','tag'),grid)
        tracks = indexed(read(root,'FD'+suffix,c,'trace'),('split','tag'),grid)
        for s,t in grid:
            r,tr = data[s,t],tracks[s,t]
            check_eval(r,K)
            check_bounds(r)
            require(tr['reference']=='double','Incorrect paired reference.')
            check_states(tr,data[s,'double'],r)
            prior = retained[s,'double']
            same(prior,r,('parts','n','support','switches','brackets','valid','ordered_pairs','ordered_triples'))
            if t=='double':
                same(prior,r,r.keys())
            else:
                save('readout',dict(parent='double',**r))
                save('trace',tr)
    for i,suffix in enumerate('FGHI'):
        grid = list(product((str(9501+i),str(9601+i)),CORRECTIONS))
        data = indexed(read(root,'FD'+suffix,c,'samples'),('seed','tag'),grid)
        for key in grid:
            r = data[key]
            require(r['name']==('ks' if c=='ks' else 'lorenz') and int(r['K'])==K
                    and min(float(r[k]) for k in ('soft_w1','hard_w1'))>=0,'Bad correction sample.')
            save('samples',r)


def collect(root,dest):
    result = defaultdict(list)
    for c,K in CASES.items():
        def save(kind,r):
            for f,a in r.items():
                if f not in ('case','name','split','tag','parent','reference','order','subset') and a!='':
                    require(math.isfinite(float(a)),'Nonfinite '+f)
            result[kind].append({'case':c,**r})
        collect_case(root,c,K,save)
        screen(root,c,K,save,{(r['split'],r['tag']):r for r in result['readout'] if r['case']==c})
    dest.mkdir(parents=True,exist_ok=True)
    for key,data in result.items():
        table(dest/f'fiber_{key}.csv',data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
