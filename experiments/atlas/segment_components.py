"""Measure chart fragmentation on a common observation graph and within each run."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import torch

from verify import encode


def graphs(run):
    """Share one neighbor search across both degrees, both roles and every gate."""
    points = run.flatten(0,1)
    n = len(points)
    neighbors = []
    for a in range(0,n,512):
        x = points[a:a+512]
        distance = torch.cdist(x,points,compute_mode='donot_use_mm_for_euclid_dist')
        distance[:,a:a+len(x)].fill_diagonal_(torch.inf)
        neighbors.append(distance.topk(min(24,n-1),largest=False,sorted=True).indices.cpu())
    nearest = torch.cat(neighbors).numpy()
    ids = np.arange(n)
    left = ids.reshape(run.shape[:2])[:,:-1].ravel()
    time = csr_matrix((np.ones(len(left),dtype=bool),(left,left+1)),shape=(n,n))
    for degree in (12,24):
        targets = nearest[:,:degree]
        pairs = np.repeat(ids,targets.shape[1]),targets.ravel()
        # connected_components treats either edge direction as a link.
        graph = csr_matrix((np.ones(targets.size,dtype=bool),pairs),shape=(n,n))
        yield 'knn_',degree,graph
        yield '',degree,graph.maximum(time)


def changes(owner):
    """Count A -> B ... B -> A excursions lasting one frame and up to three frames."""
    row,col = np.nonzero(owner[:,1:]!=owner[:,:-1])
    same = row[:-1]==row[1:]
    back = same&(owner[row[:-1],col[:-1]]==owner[row[1:],col[1:]+1])
    duration = np.diff(col)[back]
    return dict(edges=owner.size-len(owner),switches=len(row),
                returns1=int((duration==1).sum()),returns3=int((duration<=3).sum()))


def fragments(graph,mask):
    """Count each membership separately, retaining one largest component per expert."""
    pieces = outside = 0
    for use in mask.T:
        if use.any():
            count,labels = connected_components(graph[use][:,use],directed=False)
            pieces += count
            outside += len(labels)-int(np.bincount(labels).max())
    return pieces,outside


@torch.no_grad()
def evaluate(bank,run):
    """Report the pure kNN graph (knn_) and its union with time edges (as in arc_limits)."""
    if run.ndim!=3 or not run.numel() or not run.is_floating_point() or not torch.isfinite(run).all():
        raise ValueError('Expected finite nonempty trajectories of shape (batch,time,channels).')
    common = list(graphs(run))
    points = run.flatten(0,1)
    rows = []
    for tag,net in bank.items():
        s = torch.cat([net.moe.gate(encode(net,x)) for x in points.split(1024)])
        if s.ndim!=2 or len(s)!=len(points) or not s.size(1) or not torch.isfinite(s).all():
            raise ValueError('Invalid gate scores.')
        owner = s.argmax(1).cpu().numpy()
        support = (s.amax(1,keepdim=True)-s<.5).cpu().numpy()
        row = dict(tag=tag,n=len(points),K=s.size(1),**changes(owner.reshape(run.shape[:2])))
        for role,mask in [('owner',owner[:,None]==np.arange(s.size(1))),('support',support)]:
            row[role+'_points'] = int(mask.sum())
            row[role+'_active'] = int(mask.any(0).sum())
            for prefix,k,graph in common:
                parts,left = fragments(graph,mask)
                row[f'{prefix}{role}_pieces{k}'] = parts
                row[f'{prefix}{role}_outside{k}'] = left
        rows.append(row)
    return rows
