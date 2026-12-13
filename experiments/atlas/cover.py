"""Choose a chart count using only local distance distortion in training observations."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.spatial.distance import cdist

from prior import graph, centers, embedding


def stress(adj, ids, anchor, d, probes=64):
    """Relative residual after fitting one scale, on a fixed subsample of the chart."""
    if len(ids) < 2*d+2:
        return np.inf
    points, z = embedding(adj, ids, anchor, d)
    if len(points) != len(ids) or not np.isfinite(z).all():
        return np.inf
    # Select points by index, independently of distances and model outputs.
    subset = np.linspace(0, len(points)-1, min(probes,len(points))).astype(int)
    geo = dijkstra(adj[points][:,points], indices=subset)[:,subset]
    estimated = cdist(z[subset],z[subset])
    if not np.isfinite(geo).all() or np.linalg.norm(geo)<1e-10:
        return np.inf
    alpha = (geo*estimated).sum()/max(1e-12, np.sum(estimated**2))
    return float(np.linalg.norm(geo-alpha*estimated)/np.linalg.norm(geo))


def choose(x, d, seed=1, nn=40, spread=1., limit=.1, factors=(2,4,8)):
    """Use the first cover whose worst chart has stress <= limit. Report failed searches."""
    adj,_ = graph(x,nn)
    n = connected_components(adj,return_labels=False)
    history = []
    for f in factors:
        k = d*f
        if n>k:
            history.append((k,np.inf))
            continue
        dist,anchor = centers(x,adj,k,seed,False)
        best = dist.min(1)
        gap = (dist-best[:,None])/max(np.quantile(best,.90),1e-12)
        values = [stress(adj,np.flatnonzero(gap[:,j]<spread/3),c,d) for j,c in enumerate(anchor)]
        history.append((k,max(values)))
        if history[-1][1]<=limit:
            return k,history
    return None,history


if __name__=='__main__':
    from pilot import prepare, SYSTEMS, SHAPES, OUT
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--names',nargs='+',choices=SYSTEMS,default=SHAPES)
    p.add_argument('--seeds',nargs='+',type=int,default=[1,2,3])
    p.add_argument('--nn',type=int,default=40)
    p.add_argument('--limit',type=float,default=.10)
    p.add_argument('--output',type=Path,default=OUT/'cover.csv')
    args = p.parse_args()
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open('w',newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['name','seed','d','neighbors','limit','K','worst_stress','accepted'])
        for name in args.names:
            x = prepare(name,1)[1].numpy()
            d = SYSTEMS[name][0]
            for seed in args.seeds:
                k,tests = choose(x,d,seed,args.nn,limit=args.limit)
                print(name,seed,k,tests,flush=True)
                for count,result in tests:
                    writer.writerow([name,seed,d,args.nn,args.limit,count,result,int(count==k)])
                file.flush()
