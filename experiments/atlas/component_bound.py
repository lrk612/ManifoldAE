"""Maximum point coverage by one connected feasible region per expert.

This relaxation allows overlaps and unused experts. It does not test chart
injectivity or require a network to realize the assignments.
"""
from itertools import product

import numpy as np
from scipy.sparse.csgraph import connected_components

_count = getattr(int,'bit_count',lambda x:bin(x).count('1'))


def _groups(adj,good):
    groups = []
    for mask in good.T:
        ids = np.flatnonzero(mask)
        if not len(ids):
            continue
        count,labels = connected_components(adj[ids][:,ids],directed=False)
        choices = []
        for i in range(count):
            bits = np.zeros(len(good),bool)
            bits[ids[labels==i]] = True
            choices.append(int.from_bytes(np.packbits(bits,bitorder='little').tobytes(),'little'))
        groups.append(choices)
    return groups


def _maximum(groups,budget=100000):
    """Exact branch and bound. Never report an incumbent if the search times out."""
    best = 0

    def visit(groups,covered):
        nonlocal budget,best
        budget -= 1
        if budget<0:
            raise TimeoutError
        # A single remaining choice is free, since overlaps are allowed.
        while True:
            old = covered
            pending = []
            for choices in groups:
                choices = [c & ~covered for c in choices if c & ~covered]
                if len(choices)==1:
                    covered |= choices[0]
                elif choices:
                    pending.append(choices)
            groups = pending
            if old==covered or not groups:
                break
        best = max(best,_count(covered))
        if not groups:
            return

        # Within an expert the components are disjoint. Each point belonging
        # to only one remaining expert can be covered only by that expert.
        union = shared = 0
        capacity = 0
        for choices in groups:
            pool = sum(choices)
            shared |= union & pool
            union |= pool
            capacity += max(_count(c) for c in choices)
        exclusive = union & ~shared
        loss = 0
        priority = -1
        for i,choices in enumerate(groups):
            counts = [_count(c & exclusive) for c in choices]
            largest = max(counts)
            loss += sum(counts)-largest
            if largest>priority:
                index,priority = i,largest
        upper = _count(covered)+min(capacity,_count(union)-loss)
        if upper<=best:
            return
        options = groups.pop(index)
        for c in sorted(options,key=lambda c:(_count(c&exclusive),_count(c)),reverse=True):
            visit(groups,covered|c)
            if best>=upper:
                break

    try:
        visit(groups,0)
    except TimeoutError:
        return None
    return best


def bound(adj,error,tol=.05):
    """Lower bound on missed points for connected domains on the given graph."""
    error = np.asarray(error)
    if error.ndim!=2 or not error.shape[1] or adj.shape!=(len(error),len(error)):
        raise ValueError('Expected an N by K error matrix and an N by N graph.')
    if not np.isfinite(error).all() or (error<0).any() or not np.isfinite(tol) or tol<0:
        raise ValueError('Errors and tolerance must be finite and nonnegative.')
    good = error<=tol
    groups = _groups(adj,good)
    none = int((~good.any(1)).sum())
    best = _maximum(groups)
    missed = None if best is None else len(good)-best
    return dict(no_expert=none,components=sum(map(len,groups)),exact=int(best is not None),
                covered=best,uncovered=missed,connectivity_cost=None if missed is None else missed-none)


def check_ks(adj,error,tol=.05):
    """Independently enumerate the KS four-expert choices, including abstentions."""
    result = bound(adj,error,tol)
    if error.shape[1]!=4:
        raise ValueError('Expected four experts for KS.')
    options = []
    for mask in (error<=tol).T:
        ids = np.flatnonzero(mask)
        count,labels = connected_components(adj[ids][:,ids],directed=False)
        options.append([ids[:0]]+[ids[labels==j] for j in range(count)])
    expected = max(len(np.unique(np.concatenate(sets))) for sets in product(*options))
    if result['covered']!=expected:
        raise AssertionError((result,expected))
    return result
