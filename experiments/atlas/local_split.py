"""Add graph centers in failing regions, paired with equal-K global Lloyd controls."""
import argparse
import numpy as np
from scipy.sparse.csgraph import dijkstra
import torch

from pilot import prepare, SYSTEMS, OUT, load
from prior import graph, centers
from edge_cover import boundary_samples, split_count
from cover import stress
from admission import audit
from report import table
import learn
import refine


def inspect(dist, anchors, adj, d, edge, spread, limit):
    near = dist.min(1)
    width = np.quantile(near,.90)*spread
    if not np.isfinite(width) or width<=0:
        raise ValueError('The graph has no finite cover scale.')
    regions = dist-near[:,None] < width/3
    splits = np.array([split_count(*edge,m,d+1)>1 for m in regions.T])
    errors = np.array([stress(adj,np.flatnonzero(m),a,d) for m,a in zip(regions.T,anchors)])
    failed = splits if splits.any() else errors>limit
    return failed,dict(K=len(anchors),splits=int(splits.sum()),stress=max(errors),
                       minimum=int(np.bincount(dist.argmin(1),minlength=len(anchors)).min()),
                       passed=int(not failed.any()))


def search(x,d,seed,nn=40,spread=1.,limit=.10):
    adj,nbr = graph(x,nn)
    edge = boundary_samples(x.astype(float),adj,nbr,d)
    dist,anchors = centers(x,adj,2*d,seed,False)
    history = []
    while True:
        bad,stats = inspect(dist,anchors,adj,d,edge,spread,limit)
        history.append(dict(method='local',**stats))
        if not bad.any() or len(anchors)>=16*d:
            break
        # Keep all established centers. Add the most distant poorly covered sample.
        scores = np.where(bad[dist.argmin(1)],dist.min(1),-np.inf)
        idx = int(scores.argmax())
        if scores[idx]<=0:
            break
        anchors.append(idx)
        dist = np.column_stack([dist,dijkstra(adj,indices=idx)])
    other,global_ids = centers(x,adj,len(anchors),seed,False)
    _,stats = inspect(other,global_ids,adj,d,edge,spread,limit)
    history.append(dict(method='global',**stats))
    return anchors,global_ids,history


def run(args):
    name = args.name
    _,x,_,_,_ = prepare(name,1)
    d = SYSTEMS[name][0]
    tag = args.tag
    root = OUT/tag
    root.mkdir(parents=True,exist_ok=False)
    local,control,rows = search(x.numpy(),d,args.seed,args.nn,args.spread)
    meta = dict(tag=tag,name=name,seed=args.seed,nn=args.nn,spread=args.spread)
    table(root/'search.csv',[dict(**meta,**r) for r in rows])
    print('CANDIDATES',rows[-2:],flush=True)
    if args.screen or not rows[-2]['passed']:
        return
    for method,ids in [('local',local),('global',control)]:
        source = tag+'/'+method+'_init'
        dest = tag+'/'+method
        flags = ['--seed',str(args.seed),'--device',args.device]
        train = learn.arguments([source,name,'--nn',str(args.nn),'--spread',str(args.spread),*flags])
        learn.train(name,train,anchors=ids)
        refine.refine(name,refine.arguments([dest,source,name,'--uniform','--noise','.0001',*flags]))
        checks = audit(load(name,dest).eval().double(),x.double(),d)
        table(root/method/'audit.csv',[dict(**meta,method=method,**r) for r in checks])
        print(method,'admitted',sum(r['accepted'] for r in checks),len(ids),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('name',choices=SYSTEMS)
    p.add_argument('--seed',type=int,default=8)
    p.add_argument('--nn',type=int,default=40)
    p.add_argument('--spread',type=float,default=1.)
    p.add_argument('--screen',action='store_true')
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args())
