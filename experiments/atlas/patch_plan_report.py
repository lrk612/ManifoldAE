"""Cross-check discrete upper bounds against the observed gate and transfer results."""
import argparse
import math
from pathlib import Path

from report import HERE,rows,table
from segment_report import CASES,FRESH,KS,LORENZ,counts,indexed,read,require,same
from weld_report import change,soft


ROUTES = ('independent','coupled')
GATES = ('base',*ROUTES,'independent_normal','coupled_normal')
DECODERS = ('base','target','control','frame','secant','jet','protected')


def plans(assignment,splits):
    """The same set of original edges must be retained as the denominator."""
    keys = [(t,str(n)) for t in ('bounded','unbounded') for n in (1,4,16,0)]
    data = indexed(splits,('tag','parts'),keys)
    n = int(assignment['edges'])
    require(int(assignment['covered'])+int(assignment['dropped'])==n and
            int(assignment['no_candidate'])<=int(assignment['dropped']) and
            assignment['coverage_optimal']==assignment['optimal']=='1','Unproven edge assignment.')
    for (tag,k),r in data.items():
        dropped = int(r['dropped'])
        require(int(r['parents'])==n and int(r['upper'])==int(r['covered'])==n-dropped
                and 0<=int(r['forced'])<=dropped and r['optimal']=='1','Unproven grouped bound.')
        if tag=='bounded':
            require(dropped>=int(data['unbounded',k]['dropped']),'Removing restrictions lost coverage.')
    for tag in ('bounded','unbounded'):
        a = [int(data[tag,str(k)]['dropped']) for k in (1,4,16,0)]
        require(a==sorted(a,reverse=True),'Nonmonotone subdivision bounds.')
    require(int(data['bounded','1']['dropped'])>=int(assignment['dropped']),
            'Extra within-edge probes increased coverage.')


def lower(data,splits,reference):
    index = indexed(data,('split','tag'),[(s,t) for s in splits for t in DECODERS])
    for (s,tag),r in index.items():
        n = reference[s]
        require(n==int(r['roots']) and int(r['bad'])==int(r['uncovered'])+int(r['forced']),
                'Different crossing populations.')
        change(index[s,'base']['bad'],r['bad'],r['lost'],r['rescued'],n)
        a,b,p = (float(r[k]) for k in ('point_max','pair_max','pair_p95'))
        require(0<=a<=b and 0<=p<=b and math.isfinite(b) and (b>.05)==bool(int(r['bad'])),
                'Invalid error floor.')


def lookup(key):
    return {(r['case'],r['split']):r for r in rows(HERE/'results'/f'segment_{key}.csv')
            if r.get('tag','base')=='base'}


def collect(root,dest):
    prior = {k:lookup(k) for k in ('mined','roots','scores','contact')}
    samples = {(r['case'],r['seed']):r for r in rows(HERE/'results/segment_samples.csv')
               if r['tag']=='base'}
    records = {}
    def add(key,case,r):
        records.setdefault(key,[]).append(dict(case=case,**r))
    for case,K in CASES.items():
        assignment, = read(root,'NJ',case,'assignment')
        splits = read(root,'NO',case,'split')
        plans(assignment,splits)
        add('assignment',case,assignment)
        for r in splits:
            add('split',case,r)
        train = read(root,'NJ',case,'routing')
        idx = indexed(train,('tag',),[(t,) for t in ROUTES])
        require(idx['coupled',]['contradictions']=='0','Conflicting assignment on a single edge.')
        normal = read(root,'NK',case,'normal')
        indexed(normal,('tag',),[(t,) for t in ROUTES])
        for r in normal:
            add('normal',case,r)
        for r in train:
            require(int(r['targets'])+int(r['untargeted'])==int(r['conflicts']) and
                    int(r['hits'])<=int(r['targets']) and int(r['tie'])+int(r['unresolved'])==
                    2*int(r['switches']),'Inconsistent training counts.')
            add('routing',case,r)
        held = KS if case.startswith('k') else LORENZ+FRESH
        population = {s:int(prior['mined'][case,s]['roots']) for s in held}
        population['train'] = int(assignment['forbidden'])
        for job,parts in [('NP',('train',)),('NQ',held)]:
            data = read(root,job,case,'floor')
            lower(data,parts,population)
            for r in data:
                add('floor',case,r)
        grid = [(s,t) for s in held for t in GATES]
        roots = read(root,'NL',case,'roots')
        require(all((r['split'],r['tag']) in grid for r in roots) and
                len({(r['split'],r['tag'],r['expert']) for r in roots})==len(roots),
                'Duplicate or unknown crossing record.')
        scores = indexed(read(root,'NN',case,'scores'),('split','tag'),grid)
        contact = indexed(read(root,'NM',case,'contact'),('split','tag'),grid)
        for s,tag in grid:
            ref = prior['roots'][case,s]
            stats = counts([r for r in roots if r['split']==s],tag)
            same(stats,ref,('n','never','top'))
            a,b = scores[s,tag],contact[s,tag]
            require(int(a['K'])==K and int(a['d'])==2 and a['switches']==b['switches'] and
                    int(a['tie'])==2*(int(a['switches'])-int(a['interrupted'])) and
                    int(b['valid'])+int(b['interrupted'])==int(b['brackets']) and
                    int(b['failed'])<=2*int(b['valid']) and float(b['eq_error'])<=1.e-8,
                    'Mismatched switches.')
            soft(a)
            if tag=='base':
                same(stats,ref,stats.keys())
                same(a,prior['scores'][case,s],a.keys())
                same(b,prior['contact'][case,s],b.keys())
            add('roots',case,dict(split=s,tag=tag,**stats))
            add('scores',case,a)
            add('contact',case,b)
        for seed in range(9501,9505):
            data = read(root,'NR' if seed<9503 else 'NS',case,str(seed))
            sample = indexed(data,('tag',),[(t,) for t in GATES])
            same(sample['base',],samples[case,str(seed)],('soft_w1','hard_w1'))
            for r in data:
                require(int(r['seed'])==seed and int(r['K'])==K and
                        all(math.isfinite(float(r[k])) and float(r[k])>=0
                            for k in ('soft_w1','hard_w1')),'Invalid generation control.')
                add('samples',case,r)
    dest.mkdir(parents=True,exist_ok=True)
    for key,data in records.items():
        table(dest/f'patch_plan_{key}.csv',data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
