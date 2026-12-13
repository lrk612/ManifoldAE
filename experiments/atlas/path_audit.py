"""Connectivity of inferred chart domains on symmetric training-neighbor graphs."""
import numpy as np
from scipy.sparse import csr_matrix, triu
from scipy.sparse.csgraph import breadth_first_order, connected_components, minimum_spanning_tree

from prior import graph


def _barriers(upper,ends,gap,seed):
    """Minimize the largest vertex deficit along a path from seed to each point."""
    i,j = ends
    # A minimum spanning forest preserves minimax paths. Give zero-cost edges
    # positive storage weights so that SciPy keeps them, then use the true gaps.
    weights = np.maximum(gap[i],gap[j])
    weights[weights==0] = np.nextafter(0.,1.)
    edges = csr_matrix((weights,upper.indices,upper.indptr),shape=upper.shape)
    forest = minimum_spanning_tree(edges)
    order,parent = breadth_first_order(forest,seed,directed=False)
    value = np.full(len(gap),np.inf)
    value[order] = gap[order]
    # Double the ancestor distance each pass. Unreachable vertices stay infinite.
    parent[parent<0] = np.flatnonzero(parent<0)
    for _ in range((len(order)-1).bit_length()):
        value = np.maximum(value,value[parent])
        parent = parent[parent]
    return value


def audit(x,scores,degrees=(4,8,16,32,64),margins=(0.,.5)):
    """Count (expert, point) pairs. Extra margin is an infimum for open domains.

    above_one counts finite barriers strictly above one, before subtracting the
    margin. Any unreachable target makes extra_margin undefined for that row.
    """
    x,scores = np.asarray(x),np.asarray(scores,dtype=float)
    margins = tuple(margins)
    if scores.ndim!=2 or len(scores)!=len(x) or not scores.shape[1] or not np.isfinite(scores).all():
        raise ValueError('Expected finite logits for every observation.')
    if any(not np.isfinite(m) or m<0 for m in margins):
        raise ValueError('Use finite nonnegative margins.')
    owner = scores.argmax(1)
    gap = scores.max(1,keepdims=True)-scores
    runner = np.partition(scores,-2,axis=1)[:,-2] if scores.shape[1]>1 else scores[:,0]
    charts = []
    for k,loss in enumerate(gap.T):
        top = np.flatnonzero(owner==k)
        # If the expert never wins, its highest confidence is its smallest deficit.
        seed = top[(scores[top,k]-runner[top]).argmax()] if len(top) else loss.argmin()
        domains = [top if m==0 else np.flatnonzero(loss<m) for m in margins]
        charts.append((loss,seed,domains))

    results = []
    for degree in degrees:
        adj,_ = graph(x,degree)
        upper = triu(adj,k=1,format='csr')
        ends = upper.nonzero()
        rows = [dict(degree=int(degree),margin=float(m),active=0,components=0,off_main=0,
                     disconnected=0,tiny=0,extra_margin=None,finite_extra=0.,above_one=0,
                     unreachable=0) for m in margins]
        for loss,seed,domains in charts:
            barriers = None
            for r,ids in zip(rows,domains):
                if not len(ids):
                    continue
                count,labels = connected_components(adj[ids][:,ids],directed=False)
                sizes = np.bincount(labels)
                r['active'] += 1
                r['components'] += count
                r['off_main'] += len(ids)-int(sizes.max())
                r['disconnected'] += int(count>1)
                r['tiny'] += int((sizes<=2).sum())-int(sizes.max()<=2)
                if count==1 and r['margin']<=1:
                    continue
                if barriers is None:
                    barriers = _barriers(upper,ends,loss,seed)
                values = barriers[ids]
                finite = values[np.isfinite(values)]
                r['unreachable'] += len(ids)-len(finite)
                r['above_one'] += int((finite>1).sum())
                r['finite_extra'] = max(r['finite_extra'],float(finite.max())-r['margin'])
        for r in rows:
            if not r['unreachable']:
                r['extra_margin'] = r['finite_extra']
        results.extend(rows)
    return results
