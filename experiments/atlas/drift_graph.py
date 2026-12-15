"""Measure support fragmentation inside each original connected component."""
import numpy as np
from scipy.sparse.csgraph import connected_components
import torch

from arc_limits import adjacency
from handoff_split import mapping
from verify import encode


def components(graph,use):
    return connected_components(graph[use][:,use],directed=False)[1]


def origins(graph,support):
    """Label each parent's components separately. -1 marks an absent membership."""
    labels = np.full(support.shape,-1,dtype=np.int32)
    for k,use in enumerate(support.T):
        if use.any():
            labels[use,k] = components(graph,use)
    return labels


def measure(graph,labels,support,parent):
    """Count a shared point once per child, as in the overlap membership totals."""
    if len(parent)!=support.shape[1] or np.any(parent<0) or np.any(parent>=labels.shape[1]):
        raise ValueError('Invalid parent indices.')
    union = np.zeros_like(labels,dtype=bool)
    for k,use in zip(parent,support.T):
        union[:,k] |= use
    if not np.array_equal(union,labels>=0):
        raise ValueError('Child supports must preserve the original parent domains.')

    pieces = inherited = outside = detached = 0
    for k,use in zip(parent,support.T):
        if not use.any():
            continue
        child = components(graph,use)
        sizes = np.bincount(child)
        old = labels[use,k]
        # Induced components of a subset cannot cross an original component.
        source = np.empty(len(sizes),dtype=old.dtype)
        source[child] = old
        if not np.array_equal(source[child],old):
            raise ValueError('A child component crosses parent components.')
        largest = np.zeros(int(old.max())+1,dtype=sizes.dtype)
        np.maximum.at(largest,source,sizes)
        pieces += len(sizes)
        inherited += np.count_nonzero(largest)
        outside += int(sizes.sum()-sizes.max())
        detached += int(sizes.sum()-largest.sum())
    return dict(K=len(parent),active=int(support.any(0).sum()),points=int(support.sum()),
                parent_pieces=int((labels.max(0)+1).sum()),inherited=inherited,
                pieces=pieces,extra=pieces-inherited,outside=outside,detached=detached)


@torch.no_grad()
def fragments(models,buf):
    """Use the same trajectory edges, symmetric neighbours and strict margin as graph_rows."""
    points,ids,_ = buf
    if 'base' not in models or len(points)<=24:
        raise ValueError('Expected a base gate and at least 25 frames.')
    h = torch.cat([encode(models['base'],x) for x in points.split(1024)])
    gates = {}
    for tag,model in models.items():
        if tag.endswith('_fit'):
            continue
        scores = torch.cat([model.moe.gate(x) for x in h.split(1024)])
        if not torch.isfinite(scores).all():
            raise ValueError('Nonfinite gate scores.')
        gates[tag] = (scores.amax(1,keepdim=True)-scores<.5).cpu().numpy(),mapping(model).cpu().numpy()
    rows = []
    for degree,graph in adjacency(points,ids):
        labels = origins(graph,gates['base'][0])
        for tag,(support,parent) in gates.items():
            rows.append(dict(tag=tag,degree=degree,**measure(graph,labels,support,parent)))
    return rows
