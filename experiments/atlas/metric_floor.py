"""A model-independent distortion bound for two scalar charts on training data.

Sorted scalar coordinates give a path in each group of length at most
Lip(inverse) * Lip(encoder) * diameter. Their union costs at least the
minimum two-component spanning forest. The bound concerns Euclidean
distortion on these samples, not topology or reconstruction error.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
import torch

from pilot import OUT, ROOT, prepare
import data.pde as pde
from report import table


@torch.no_grad()
def distances(x,device,tile=512):
    """Direct differences avoid cancellation for nearly identical frames."""
    d = np.empty((len(x),len(x)),dtype=np.float64)
    for i in range(0,len(x),tile):
        a = x[i:i+tile].to(device=device,dtype=torch.double)
        for j in range(0,i+1,tile):
            b = a if i==j else x[j:j+tile].to(device=device,dtype=torch.double)
            v = torch.cdist(a,b,compute_mode='donot_use_mm_for_euclid_dist').cpu().numpy()
            d[i:i+tile,j:j+tile] = v
            d[j:j+tile,i:i+tile] = v.T
    if not np.isfinite(d).all():
        raise ValueError('Non-finite pairwise distance')
    return d


def bound(d):
    # Contract zero-cost duplicate edges. Each row's first zero is its representative.
    keep = np.flatnonzero(d.argmin(1)==np.arange(len(d)))
    diameter = d.max()
    forest = 0.
    if len(keep)>2:
        if len(keep)<len(d):
            d = d[np.ix_(keep,keep)]
        # Sparse input preserves positive edges below SciPy's dense cutoff.
        edges = minimum_spanning_tree(csr_matrix(np.triu(d,1)),overwrite=True).data
        if len(edges)!=len(keep)-1:
            raise ValueError('Incomplete spanning tree')
        forest = np.sort(edges)[:-1].sum()
    return dict(distinct=len(keep),diameter=diameter,forest=forest,
                lower=forest/(2*diameter) if diameter else None)


def audit(name,x,device):
    sizes = (512,1024,2048,4096)
    if len(x)<sizes[-1]:
        raise ValueError('Need at least 4096 training observations')
    order = np.random.default_rng(20261213).permutation(len(x))[:sizes[-1]]
    d = distances(x[order],device)
    for n in sizes:
        base = dict(name=name,K=2,d=1,n=n)
        yield dict(base,block=n,center=None,**bound(d[:n,:n]))
        # Reuse 64 random centers across sizes. A block includes its center.
        near = d[:64,:n].copy()
        np.fill_diagonal(near,-1.)
        neighbors = near.argsort(axis=1,kind='stable')
        for k in ((64,128,256,512) if n==sizes[-1] else (64,)):
            for center,ids in zip(order[:64],neighbors[:,:k]):
                yield dict(base,block=k,center=center,**bound(d[np.ix_(ids,ids)]))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='+',choices=('circle','lo','fhn_stable','cylinder'))
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    cfg = p.parse_args()
    torch.set_num_threads(1)
    pde.RAW = cfg.source/'data/raw'
    folder = OUT/'metric_floor'
    folder.mkdir(parents=True,exist_ok=True)
    for name in cfg.names:
        dest = folder/f'{name}.csv'
        if dest.exists():
            raise FileExistsError(dest)
        x = prepare(name,1)[1] if name=='circle' else pde.load_data(name)['diffusion_train']
        table(dest,list(audit(name,x,cfg.device)))
