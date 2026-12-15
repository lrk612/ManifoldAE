"""Audit the shared crossing pools, coverage changes and decoder-only comparisons."""
import argparse
from collections import defaultdict
from itertools import product
import math
from pathlib import Path

from braid_report import CASES,FRESH,KS,LATE,LORENZ,check_eval
from report import HERE,rows,table
from segment_report import indexed,read,require,same


CUTS = ('0.0','0.01','0.05','0.1')
MODES = ('base','route','axis','contrast','flow')
PEAK = ('peak','center','narrow')


def training(root,c,K,save):
    options = indexed(read(root,'GAA',c,'options'),('area','cutoff'),product(('root','arc'),CUTS))
    for (area,cut),r in options.items():
        first = options['root',cut]
        same(first,r,('n','both_top'))
        n,live,distinct,missing,one = [int(r[f]) for f in
                                       ('n','live_distinct','distinct','missing_any','replace_one')]
        require(0<=live<=distinct<=n-missing and 0<=one<=distinct,'Invalid alternate counts.')
        for f in ('live_distinct','distinct','replace_one','any_other','old_pair'):
            require(int(r[f])<=int(first[f]),'Arc without usable endpoints.')
        save('options',r)
    raw = {}
    planes = []
    for job,modes in [('GAB',MODES),('GBA',PEAK)]:
        raw.update(indexed(read(root,job,c,'training'),('tag',),product(modes)))
        planes.extend(read(root,job,c,'planes'))
    labels = {r['chart'] for r in planes}
    cuts = indexed(planes,('tag','chart'),product(MODES[2:]+PEAK,sorted(labels)))
    require(all(0<=int(k)<K for k in labels),'Out of range parent.')
    width = {}
    for (tag,),r in raw.items():
        width[tag] = K if tag in ('base','route') else K+len(labels)
        require(0<int(r['active'])<=int(r['K'])==width[tag] and
                int(r['valid'])+int(r['interrupted'])==int(r['brackets']),'Invalid training run.')
        if tag in PEAK:
            require(int(r['changed_parent'])==0,'Peak split changed a winner.')
        elif tag!='route':
            require(0<=float(r['weight_gap'])<1.e-5,'Parent probabilities changed.')
        save('training',r)
        if width[tag]>K:
            total = sum(int(cuts[tag,k]['n']) for k in labels)
            require(total==int(options['root','0.0']['n']),'Missing training roots.')
    for (tag,k),r in cuts.items():
        same(cuts['axis',k],r,('n','frames','edges'))
        require(0<=int(r['separated'])<=int(r['n']),'Impossible split count.')
        if tag=='peak':
            same(cuts['contrast',k],r,('quantile','separated'))
        if tag=='narrow':
            same(cuts['center',k],r,('quantile',))
            require(int(r['separated'])>=int(cuts['center',k]['separated']),'Lost separation.')
        save('planes',r)
    return width


def account(r,ref,gate):
    same(ref,r,('pool','before'))
    same(gate,r,('pool','before','after','lost','gained','owned','copies'))
    q = {k:int(a) for k,a in r.items() if k not in ('tag','split','cutoff')}
    b,a,l,g = [q[f] for f in ('before','after','lost','gained')]
    require(min(q.values())>=0 and b-l+g==a and l<=b and b+g<=q['pool'] and
            q['owned']<=a<=q['copies']<=2*a,'Inconsistent parent collisions.')
    require(q['disjoint']<=q['accepted']<=q['lost_accurate']<=q['lost_covered']<=l and
            q['lost_covered']+q['lost_uncovered']==l and
            q['accepted']<=q['old_distinct']<=q['old_accurate']<=b-q['old_uncovered'],
            'Invalid replacement counts.')
    if r['tag'].split('_')[0] in PEAK:
        require(g==0,'Max-preserving split activated a new parent collision.')


def check_frames(r,ref,gate,K):
    check_eval(r,K)
    same(ref,r,('n','old_members'))
    same(gate,r,('parent_lost','parent_gained','moved','support','internal','valid','interrupted'))
    i,j,f = [int(r[k]) for k in ('internal','internal_failed','external_failed')]
    require(0<=j<=2*i and 0<=f<=2*(int(r['valid'])-i) and j+f==int(r['failed']),
            'Invalid sibling switches.')
    require(int(r['uncovered'])==int(ref['uncovered'])+int(r['lost_frames'])-int(r['recovered_frames'])
            and 0<=int(r['moved_bad'])<=int(r['moved'])<=int(r['n']),'Inconsistent frame coverage.')
    mode = r['tag'].split('_')[0]
    if mode in PEAK:
        require(all(int(r[f])==0 for f in ('moved','parent_lost','parent_gained')),
                'Parent domain changed.')
        if mode==r['tag']:
            same(ref,r,('hard','uncovered','bad_top','worst_top'))
    elif mode==r['tag'] and mode!='route':
        same(ref,r,('soft',))


def reference(c,kind,key):
    return {r[key]:r for r in rows(HERE/'results'/f'fiber_{kind}.csv')
            if r['case']==c and r['tag']=='double_guard'}


def evaluate(root,c,width,save):
    ref = reference(c,'readout','split')
    seen = {}
    for family,modes in [('GA',MODES),('GB',('base',*PEAK))]:
        for i,suffix in enumerate('GHIJ'):
            if i and c=='ks':
                continue
            splits = KS if c=='ks' else (LORENZ,FRESH,LATE[:2],LATE[2:])[i]
            tags = [m+s for m in modes for s in ('','_fit')]
            def block(kind,keys,grid):
                return indexed(read(root,family+suffix,c,kind),keys,grid)
            scores = block('readout',('split','tag'),product(splits,tags))
            roots = block('roots',('split','tag','cutoff'),product(splits,tags,CUTS))
            graphs = block('graph',('split','tag','degree','role'),
                           product(splits,modes,('8','24'),('owner','support')))
            for (s,tag),r in scores.items():
                mode = tag.split('_')[0]
                check_frames(r,scores[s,'base'],scores[s,mode],width[mode])
                if tag=='base':
                    same(ref[s],r,('n','support','hard','soft','failed','valid','uncovered','bad_top'))
            for (s,tag,cut),r in roots.items():
                account(r,roots[s,'base',cut],roots[s,tag.split('_')[0],cut])
                if cut!=CUTS[0]:
                    prev = roots[s,tag,CUTS[CUTS.index(cut)-1]]
                    require(all(int(r[k])<=int(prev[k]) for k in r if k not in ('tag','split','cutoff')),
                            'Increasing counts under stricter distance.')
            for (s,tag,d,role),r in graphs.items():
                points = scores[s,tag]['n' if role=='owner' else 'support']
                require(int(r['K'])==width[tag] and int(r['points'])==int(points)
                        and 0<int(r['active'])<=int(r['pieces'])<=int(points),'Graph mismatch.')
                if d=='24':
                    alt = graphs[s,tag,'8',role]
                    require(all(int(r[f])<=int(alt[f]) for f in ('pieces','outside','disconnected')),
                            'A denser graph fragmented.')
            for kind,records in [('readout',scores),('roots',roots),('graph',graphs)]:
                for key,r in records.items():
                    if (kind,key) in seen:
                        same(seen[kind,key],r,r.keys())
                    else:
                        seen[kind,key] = r
                        save(kind,r)


def generation(root,c,width,save):
    ref = reference(c,'samples','seed')
    for family,modes in [('GA',MODES),('GB',PEAK)]:
        for i,suffix in enumerate('CDEF'):
            seeds = (str(9501+i),str(9601+i))
            tags = [m+s for m in modes for s in ('','_fit')]
            data = indexed(read(root,family+suffix,c,'samples'),('seed','tag'),product(seeds,tags))
            for (seed,tag),r in data.items():
                require(int(r['K'])==width[tag.split('_')[0]] and r['name']==ref[seed]['name']
                        and min(float(r[k]) for k in ('soft_w1','hard_w1'))>=0,'Incorrect sampler.')
                if tag=='base':
                    same(ref[seed],r,('soft_w1','hard_w1'))
                save('samples',r)


def check_margins(root,c,save,records):
    axes = ('0.0','0.125','0.25','0.5','1.0','2.0')
    splits = KS if c=='ks' else LORENZ+FRESH+LATE
    tags = [t+'_fit' for t in PEAK]
    metrics = {(r['split'],r['tag']):r for r in records['readout'] if r['case']==c}
    counts = {(r['split'],r['tag']):r for r in records['roots']
              if r['case']==c and r['cutoff']=='0.0'}
    raw = indexed(read(root,'GCG',c,'margins'),('split','tag','factor','role'),
                  product(splits,tags,axes,('internal','external')))
    for s,tag in product(splits,tags):
        score = metrics[s,tag]
        for role in ('internal','external'):
            n = int(score['internal'])
            if role=='external':
                n = int(score['valid'])-n
            prev = raw[s,tag,'0.0',role]
            for key in axes:
                r = raw[s,tag,key,role]
                same(r,prev,('n','inaccurate','accurate_parent_exit'))
                same(r,raw[s,tag,key,'internal'],('after','copies'))
                total = sum(int(r[f]) for f in ('inaccurate','accurate_parent_exit','accurate_child_exit'))
                require(int(prev['failed'])<=int(r['failed'])==total<=2*n==int(r['n'])
                        and int(prev['after'])>=int(r['after']) and int(prev['copies'])>=int(r['copies']),
                        'Non-monotone or miscounted fixed-margin probe.')
                if key=='0.0':
                    require(r['after']==counts[s,tag]['before'] and r['accurate_child_exit']=='0',
                            'Incorrect parent bound.')
                if key=='1.0':
                    same(counts[s,tag],r,('after','copies'))
                    require(r['failed']==score[role+'_failed'],'Did not recover the fitted model.')
                prev = r
                save('margins',r)


def collect(root,dest):
    tables = defaultdict(list)
    for c,K in CASES.items():
        def save(kind,r):
            for k,v in r.items():
                if k not in ('area','name','role','tag','split'):
                    if v=='' and k.startswith('triple_') and r['ordered_triples']=='0':
                        continue
                    require(math.isfinite(float(v)),f'Invalid {kind} {k}.')
            tables[kind].append(dict(case=c,**r))
        width = training(root,c,K,save)
        evaluate(root,c,width,save)
        generation(root,c,width,save)
        check_margins(root,c,save,tables)
    dest.mkdir(parents=True,exist_ok=True)
    for key,data in tables.items():
        table(dest/f'handoff_{key}.csv',data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
