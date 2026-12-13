"""Screen graph covers for separated boundary traces using observed neighbors only."""
import argparse
import csv
from scipy.sparse.csgraph import connected_components
import numpy as np

from pilot import OUT, prepare, SHAPES, SYSTEMS
from prior import graph, centers
from cover import stress


def boundary_samples(x,adj,neighbors,d,threshold=.55):
    """One-sided neighborhoods have nonzero mean normalized tangent displacement."""
    # Orthogonal coordinates on the sample span speed up the local SVD.
    u,s,_ = np.linalg.svd(x-x.mean(0),full_matrices=False)
    points = u*s
    strength,orientation = [],[]
    for ids in np.array_split(np.arange(len(x)),max(1,len(x)//256)):
        dx = points[neighbors[ids]]-points[ids,None]
        vh = np.linalg.svd(dx-dx.mean(1,keepdims=True),full_matrices=False)[2][:,:d]
        local = dx@vh.swapaxes(1,2)
        mean = (local/np.linalg.norm(local,axis=2,keepdims=True).clip(1.e-9)).mean(1)
        strength.extend(np.linalg.norm(mean,axis=1))
        orientation.extend(np.einsum('bi,bij->bj',mean,vh))
    ids = np.flatnonzero(np.asarray(strength)>threshold)
    normal = np.asarray(orientation)[ids]
    graph = adj.astype(bool)
    # Link close samples with consistent inward directions, even across a
    # single missed boundary observation.
    edge = (graph[ids]@graph[:,ids]+graph[ids][:,ids]).tocoo()
    same = (normal[edge.row]*normal[edge.col]).sum(1)>0
    edge.data &= same
    edge.eliminate_zeros()
    return ids,edge.tocsr()


def split_count(ids,edge,region,min_points):
    selected = np.flatnonzero(region[ids])
    local = edge[selected][:,selected]
    labels = connected_components(local,return_labels=True)[1]
    return int((np.bincount(labels)>=min_points).sum())


def core_splits(x,d,nn,seed,k):
    """Check for disjoint boundary traces where the prior has full supervision."""
    adj,nbr = graph(x,nn)
    ids,edge = boundary_samples(x.astype(float),adj,nbr[:,:nn//2],d)
    dist,anchors = centers(x,adj,k,seed,False)
    near = dist.min(1)
    core = dist-near[:,None] <= np.quantile(near,.90)/6
    return [i for i,region in enumerate(core.T) if split_count(ids,edge,region,d+1)>1]


def screen(x,d,seeds,nn=40,limit=.10):
    adj,nbr = graph(x,nn)
    ids,edge = boundary_samples(x.astype(float),adj,nbr,d)
    for seed in seeds:
        for k in (2*d,4*d,8*d,16*d):
            dist,anchors = centers(x,adj,k,seed,False)
            nearest = dist.min(1)
            gap = (dist-nearest[:,None])/np.quantile(nearest,.9)
            mask = gap < 1./3
            counts = [split_count(ids,edge,region,d+1) for region in mask.T]
            values = [stress(adj,np.flatnonzero(region),anchor,d)
                      for anchor,region in zip(anchors,mask.T)]
            accept = max(values)<=limit and max(counts)<=1
            yield dict(seed=seed,d=d,K=k,boundary_samples=len(ids),
                       split_charts=sum(c>1 for c in counts),worst_stress=max(values),
                       accepted=int(accept))
            if accept:
                break


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--names',nargs='+',choices=SHAPES,default=SHAPES)
    p.add_argument('--seeds',nargs='+',type=int,default=[1,2,3])
    p.add_argument('--data-seed',type=int,default=1)
    cfg = p.parse_args()
    folder = OUT/'edge_cover'
    folder.mkdir(parents=True,exist_ok=True)
    for name in cfg.names:
        x = prepare(name,cfg.data_seed)[1].numpy()
        rows = [dict(name=name,data_seed=cfg.data_seed,**r)
                for r in screen(x,SYSTEMS[name][0],cfg.seeds)]
        with (folder/f'{name}_{cfg.data_seed}.csv').open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for row in rows:
            print(row,flush=True)
