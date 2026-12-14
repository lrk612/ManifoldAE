"""One-to-one matching of crossings before and after an encoder update."""
import math

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree


def ordered(roots,n):
    pair,t = roots
    if (pair.ndim!=2 or pair.shape!=(len(pair),2) or pair.shape!=t.shape
            or pair.dtype not in (torch.int32,torch.int64) or not t.is_floating_point()):
        raise ValueError('Expected edge indices and fractions of shape (N,2).')
    p,u = pair.cpu().long().numpy(),t.detach().cpu().double().numpy()
    if (p<0).any() or (p>=n).any() or not ((u>=0)&(u<=1)).all():
        raise ValueError('Invalid root edge or fraction.')
    # An intersection is unordered. Within a single run, matching earlier to
    # earlier minimizes the maximum time deviation, even at a shared endpoint.
    order = np.lexsort((u,p),axis=1)
    return np.take_along_axis(p,order,1),np.take_along_axis(u,order,1)


def match(ids,old,new,tol=.5):
    """Match one expert's roots by run pair and maximum time drift in frames.

    ids contains every left frame index, including edges outside this chart.
    Each root is indexed into ids. A gap in ids separates consecutive runs.
    Return matched old indices, new indices and drifts, ordered by old index.
    """
    if (ids.ndim!=1 or ids.dtype not in (torch.int32,torch.int64)
            or not math.isfinite(tol) or tol<0):
        raise ValueError('Expected integer frame indices and nonnegative finite tolerance.')
    ids = ids.cpu().long().numpy()
    if (ids[1:]<=ids[:-1]).any():
        raise ValueError('Frame indices must increase strictly.')
    runs = np.cumsum(np.r_[0,np.diff(ids)!=1])
    a,u = ordered(old,len(ids))
    b,v = ordered(new,len(ids))

    # Edge indices have unit spacing within a run. Use them instead of large
    # absolute timestamps, then remove cross-run candidates and check drift.
    padding = 4*np.spacing(float(max(1,len(ids))))
    edges = cKDTree(a+u).sparse_distance_matrix(cKDTree(b+v),tol+padding,
                                               p=np.inf,output_type='coo_matrix')
    i,j = edges.row,edges.col
    def drift(i,j):
        return np.abs((a[i]-b[j])+(u[i]-v[j])).max(1)
    d = drift(i,j)
    ok = (runs[a[i]]==runs[b[j]]).all(1)&(d<=tol)
    i,j,d = i[ok],j[ok],d[ok]
    if len(i):
        # Positive weights preserve perfect coincidences in the sparse graph.
        # Each unmatched row costs more than all possible real edges together.
        n,m = len(a),len(b)
        dummy = np.arange(n)
        cost = np.r_[1.+d/max(1.,tol),np.full(n,2.*min(n,m)+1.)]
        graph = csr_matrix((cost,(np.r_[i,dummy],np.r_[j,m+dummy])),shape=(n,m+n))
        left,right = min_weight_full_bipartite_matching(graph)
        i,j = left[right<m],right[right<m]
        d = drift(i,j)
    return old[0].new_tensor(i),new[0].new_tensor(j),old[1].new_tensor(d)
