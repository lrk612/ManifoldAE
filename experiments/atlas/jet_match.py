"""Compare sparse-trajectory intersections on identical unordered edge pairs."""
from collections import defaultdict

import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial.distance import cdist


def ordered(pair,t):
    if (pair.ndim!=2 or pair.size(1)!=2 or pair.shape!=t.shape or pair.device!=t.device
            or pair.dtype not in (torch.int32,torch.int64) or not t.is_floating_point()
            or not ((pair>=0)&(t>0)&(t<1)).all()):
        raise ValueError('Expected edge rows and interior times of shape (N,2).')
    pair,order = pair.long().sort(dim=1)
    return pair,t.gather(1,order)


def target(pair,t,length,stride):
    """Map fine roots to the retained intervals of v[:,::stride] in pack order."""
    if length<2 or stride not in (1,2):
        raise ValueError('Expected at least two frames and stride 1 or 2.')
    pair,t = ordered(pair,t)
    # Packed row numbers skip the last vertex of every run.
    n = length-1
    run,edge = pair//n,pair%n
    count,local = n//stride,edge//stride
    keep = (local<count).all(1)
    keep &= (run[:,0]!=run[:,1]) | (local[:,1]-local[:,0]>1)
    return (run*count+local)[keep],((edge%stride+t)/stride)[keep]


def groups(roots):
    pair,t = ordered(*roots)
    result = defaultdict(list)
    for edges,times in zip(pair.tolist(),t.tolist()):
        result[tuple(edges)].append(times)
    return result


def compare(ref,trial):
    """Count pair coverage separately from one-to-one root recovery."""
    gold,estimated = groups(ref),groups(trial)
    common = gold.keys() & estimated.keys()
    # Allow a rounding unit for times stored at the inclusive 0.1 boundary.
    tol = .1+max(torch.finfo(t.dtype).eps for _,t in (ref,trial))
    close = 0
    for key in common:
        a,b = gold[key],estimated[key]
        if len(a)==len(b)==1:
            close += max(abs(x-y) for x,y in zip(a[0],b[0]))<=tol
            continue
        # Multiple roots can share a pair. Greedy nearest assignment can miss a match.
        valid = cdist(a,b,metric='chebyshev')<=tol
        matched = maximum_bipartite_matching(csr_matrix(valid),perm_type='column')
        close += int((matched>=0).sum())
    return dict(gold=len(gold),estimated=len(estimated),matched=len(common),
                roots=len(ref[0]),predicted=len(trial[0]),close=close)
