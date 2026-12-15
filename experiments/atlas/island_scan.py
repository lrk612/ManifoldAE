"""Follow fixed candidate components while varying density and graph degree."""
import argparse

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from chord_base import dataset
from chord_train import model
from flow_test import heldout
from pilot import OUT, neighbors
from report import table
from sector_split_eval import band, readout


def graphs(x, degrees=(4,8,16,32)):
    # Build the graph before masking. In-chart kNN would join remote islands.
    near = neighbors(x,max(degrees)).cpu().numpy()
    for k in degrees:
        i = np.arange(len(x)).repeat(k)
        j = near[:,:k].ravel()
        yield k,csr_matrix((np.ones(len(j),np.int8),(i,j)),shape=(len(x),len(x)))


def components(adj,mask):
    ids = np.flatnonzero(mask)
    count,labels = connected_components(adj[ids][:,ids],directed=False)
    sizes = np.bincount(labels)
    full = np.full(len(mask),-1,dtype=int)
    # Stable numbering by decreasing size. The first component is the anchor.
    order = np.argsort(-sizes,kind='stable')
    full[ids] = np.argsort(order)[labels]
    return full,sizes[order]


def compare(labels,sizes,ref=None):
    result = dict(points=int(sizes.sum()),components=len(sizes),
                  largest=int(sizes[0]) if len(sizes) else 0,
                  second=int(sizes[1]) if len(sizes)>1 else 0)
    if ref is None:
        return result
    old = labels[:len(ref)]
    if not np.array_equal(old>=0,ref>=0):
        raise ValueError('Original domain changed')
    main = old[ref==0]
    # Recomputing kNN after densification can also break old edges.
    same = old==np.bincount(main).argmax() if len(main) else np.zeros_like(old,bool)
    return dict(result,original=len(main),retained=int(same[ref==0].sum()),
                outside=int((ref>0).sum()),joined=int(same[ref>0].sum()))


def measure(net,x,radius,graphs_by_set,train=False):
    _,scores,err,_ = readout(net,x,1/radius)
    mask = band(scores)
    winner = scores.argmax(1)
    for j in range(scores.size(1)):
        for domain,keep in [('candidate',mask[:,j]),('accurate',mask[:,j]&(err[:,j]<=.05)),
                            ('top',winner==j)]:
            ref = None
            for cohort,graph in graphs_by_set.items():
                n = graph[8].shape[0]
                part = keep[:n].numpy()
                if not train and ref is None:
                    ref = components(graph[8],part)[0]
                for k,adj in graph.items():
                    yield dict(expert=j,domain=domain,cohort=cohort,k=k,
                               **compare(*components(adj,part),ref))


@torch.no_grad()
def scan(tag,data_seed):
    dest = OUT/tag/f'd{data_seed}.csv'
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    ds = dataset(data_seed)
    x = ds.high.contiguous()
    r = float((x-x.mean(0)).square().sum(1).mean().sqrt())
    nets = {(m,s,a):model('chordFit',data_seed,s,m,a).double().eval()
            for m in ('diffusion','clean') for s in (11,17,23) for a in ('difference','quarter')}
    records = []
    def collect(pts,adj,train=False):
        for (mode,seed,arm),net in nets.items():
            records.extend(dict(data_seed=data_seed,mode=mode,seed=seed,arm=arm,**row)
                           for row in measure(net,pts,r,adj,train))
    collect(x.double(),{'train':dict(graphs(x.double()))},True)
    table(dest.with_name(f'train{data_seed}.csv'),records)
    records.clear()
    tracks = [heldout(ds,i).double().flatten(0,1) for i in (451177,451174,451175)]
    pool = torch.cat(tracks)
    collect(pool,{'original':dict(graphs(tracks[0])),'pooled':dict(graphs(pool))})
    table(dest,records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--data-seed',type=int,required=True)
    torch.set_num_threads(1)
    scan(**vars(p.parse_args()))
