"""Check independent arc searches and reconstruct every access count from its roots."""
import argparse
from collections import Counter
from itertools import product
import math
from pathlib import Path

from regression_report import CASES
from report import HERE,rows,table


FLAGS = ('pass_both','point','point_in','edge','edge_in','near')
CUTS = ('0.0','0.001','0.01')
LORENZ = ('20270502','20270530','20270606')


def left_ids(*blocks):
    """Original frame offsets, excluding the last observation of every run."""
    offset,ids = 0,set()
    for runs,length in blocks:
        ids.update(offset+i for i in range(runs*length) if i%length!=length-1)
        offset += runs*length
    return ids


def search(folder,layout,K,parts):
    data = rows(folder/'search.csv')
    index = {(r['split'],int(r['expert'])):r for r in data}
    if len(data)!=len(index) or set(index)!=set(product(layout,range(K))):
        raise ValueError(f'Incomplete or repeated search in {folder}.')
    for (split,k),r in index.items():
        n,m,a,b,c,d = (int(r[key]) for key in 'edges eligible starts roots inside owned'.split())
        if (n!=len(layout[split]) or not 0<=m<=n or
                not 0<=d<=c<=b<=a<=parts**2*m*(m-1)//2):
            raise ValueError(f'Invalid search counts in {folder}, {split}, chart {k}.')
    return index


def details(folder,split,ids):
    path = folder/(split+'.csv')
    data = rows(path) if path.exists() else []
    seen = set()
    for r in data:
        a,b,k = (int(r[key]) for key in ('a','b','expert'))
        u,v,d,e,c = (float(r[key]) for key in ('u','v','distance','error','cost'))
        key = k,a,b,round(u*1.e7),round(v*1.e7)
        if (key in seen or a not in ids or b not in ids or b<=a+1
                or not 1.e-6<min(u,v)<=max(u,v)<1.-1.e-6 or not 1.e-5<d<=2*e+1.e-8
                or not math.isfinite(e) or any(r[f] not in ('True','False') for f in ('top',*FLAGS))):
            raise ValueError(f'Invalid root in {path}.')
        seen.add(key)
        top,ok,p,pi,g,gi,near = (r[f]=='True' for f in ('top',*FLAGS))
        if (ok!=(e<=.05) or not gi<=pi<=p or not gi<=near<=g<=p or not c>0
                or top and c<.5 or g!=math.isfinite(c) or near!=(c<=1.)):
            raise ValueError(f'Inconsistent substitute feasibility in {path}.')
    if folder.name=='l8' and split=='20270502':
        # Left indices identify the two Hermite segments, not the ODE time fractions.
        hit, = [r for r in data if (r['expert'],r['a'],r['b'])==('7','1218','6226')]
        if (hit['top']!=hit['pass_both'] or hit['top']!='True' or
                abs(float(hit['distance'])-.0348074239514)>1.e-9):
            raise ValueError('Lost the known chart 7 crossing.')
    return data


def access(folder,layout,index,K):
    data = rows(folder/'access.csv')
    blocks = {(r['split'],r['cut'],r['subset']):r for r in data}
    if len(blocks)!=len(data) or set(blocks)!=set(product(layout,CUTS,('all','top'))):
        raise ValueError(f'Incomplete access table in {folder}.')
    for split,ids in layout.items():
        group = details(folder,split,ids)
        for subset,column in [('all','inside'),('top','owned')]:
            use = [r for r in group if subset=='all' or r['top']=='True']
            count = Counter(int(r['expert']) for r in use)
            if set(count)-set(range(K)) or any(count[k]!=int(index[split,k][column]) for k in range(K)):
                raise ValueError(f'Access and search populations disagree in {folder}, {split}.')
            for cut in CUTS:
                chosen = [r for r in use if float(r['distance'])>float(cut)]
                row = blocks[split,cut,subset]
                if int(row['n'])!=len(chosen) or any(
                        int(row[f])!=sum(r[f]=='True' for r in chosen) for f in FLAGS):
                    raise ValueError(f'Unexpected access counts in {folder}, {split}, {subset}, {cut}.')
    return data


def collect(root,dest):
    scans,checks = [],[]
    for case,K in CASES.items():
        if case.startswith('ks'):
            train = dict(train=left_ids((1,3939),(1303,21)))
            test = dict(standard=left_ids((1,1313)),bursts=left_ids((428,21)))
        else:
            train = dict(train=left_ids((16,2000)))
            test = dict.fromkeys(LORENZ,left_ids((10,2000)))
        for layout,coarse,fine,probe in ((train,'GN','GR','GP'),(test,'GO','GS','GQ')):
            for parts,job in ((2,coarse),(4,fine)):
                index = search(root/('study'+job)/case,layout,K,parts)
                scans.extend(dict(case=case,parts=parts,**r) for r in index.values())
                # Only the two-subchord run supplies the detailed substitution audit.
                if parts==2:
                    records = access(root/('study'+probe)/case,layout,index,K)
                    checks.extend(dict(case=case,**r) for r in records)
    dest.mkdir(exist_ok=True,parents=True)
    table(dest/'arc_search.csv',scans)
    table(dest/'arc_access.csv',checks)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
