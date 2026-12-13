"""Screen unordered training observations for a stable open one-dimensional path.

All graph distances use at most 32 training PCs. Lengths and turning angles use
the same scores before whitening. This is a finite-sample screen, not a proof
of topology. No frame indices are used to pick the direction of the path.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, minimum_spanning_tree
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
import torch


RIDGES = (.02,.03,.05,.10,.15)


@torch.no_grad()
def _scores(x):
    if x.ndim!=2 or len(x)<6 or not x.shape[1] or not x.is_floating_point():
        raise ValueError('Need at least six finite observations in a floating matrix.')
    a = x.detach().cpu()
    a = a-a.mean(0)
    if not all(torch.isfinite(v).all() for v in a.split(128)):
        raise ValueError('Non-finite training observations.')
    q = min(32,len(a)-1,a.shape[1])
    # Keep a private PCA seed and leave training RNGs untouched.
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(20261213)
        _,s,v = torch.pca_lowrank(a,q=q,center=False,niter=4)
    if not s[0]>0:
        raise ValueError('No variation in the training set.')
    f = a@v
    residual = sum(float((t-u@v.T).square().sum()) for t,u in zip(a.split(128),f.split(128)))
    retained = 1.-residual/sum(float(t.square().sum()) for t in a.split(128))
    return f.double().numpy(),(s/s[0]).double().numpy(),retained


def _forest(f):
    """Minimum spanning forest of the symmetric 5-NN graph."""
    n = len(f)
    d,j = cKDTree(f).query(f,k=6)
    d[j==np.arange(n)[:,None]] = np.inf
    idx = d.argsort(axis=1)[:,:5]
    d,j = (np.take_along_axis(a,idx,axis=1) for a in (d,j))
    duplicate = int((d[:,0]==0).sum())
    rows = np.arange(n).repeat(5)
    graph = csr_matrix((d.ravel().clip(min=1.e-300),(rows,j.ravel())),shape=(n,n))
    tree = minimum_spanning_tree(graph.maximum(graph.T))
    i,j = tree.nonzero()
    edges = set((np.minimum(i,j)*np.int64(n)+np.maximum(i,j)).tolist())
    tree = tree+tree.T
    degree = tree.getnnz(axis=1)
    leaves = np.flatnonzero(degree==1)
    row = dict(components=n-len(edges),leaves=len(leaves),branches=int((degree>2).sum()),
               duplicates=duplicate)
    path = None
    if len(edges)==n-1 and len(leaves)==2 and not duplicate:
        path = breadth_first_order(tree,leaves[0],directed=False,return_predecessors=False)
    return row,edges,path


def _geometry(f,path,diameter):
    delta = np.diff(f[path],axis=0)
    step = np.linalg.norm(delta,axis=1)
    direction = delta/step[:,None]
    cos = (direction[1:]*direction[:-1]).sum(1)
    turn = np.rad2deg(np.arccos(np.clip(cos,-1.,1.)))
    gap = np.linalg.norm(f[path[-1]]-f[path[0]])
    return dict(length_ratio=float(step.sum()/diameter),turn_p95=float(np.quantile(turn,.95)),
                turn_max=float(turn.max()),endpoint_ratio=float(gap/np.median(step)),
                endpoint_over_max=float(gap/step.max()),endpoint_over_diameter=float(gap/diameter))


def _audit(x):
    f,s,retained = _scores(x)
    rows,sets,paths = [],[],[]
    diameter = None
    for ridge in (None,*RIDGES):
        u = f if ridge is None else f/np.sqrt(s*s+ridge**2)
        stats,edges,path = _forest(u)
        row = dict(n=len(x),pcs=len(s),retained=retained,ridge=ridge,**stats,
                   path=int(path is not None),length_ratio=None,turn_p95=None,turn_max=None,
                   endpoint_ratio=None,endpoint_over_max=None,endpoint_over_diameter=None)
        if path is not None:
            if diameter is None:
                diameter = pdist(f).max()
            row.update(_geometry(f,path,diameter))
        rows.append(row)
        sets.append(edges)
        paths.append(path)
    # The unwhitened control is reported but is not a vote.
    common = set.intersection(*sets[1:])
    union = set.union(*sets[1:])
    same = common==union
    r = rows[1]
    # A spanning tree also cuts closed loops. Reject a short closing chord,
    # a gap comparable to ordinary sampling gaps, and local reversals.
    ok = (same and all(p is not None for p in paths[1:]) and r['turn_max']<90.
          and r['endpoint_over_max']>2. and r['endpoint_over_diameter']>.05)
    for row,edges in zip(rows,sets):
        row.update(jaccard=len(edges&sets[1])/len(edges|sets[1]),
                   consensus=len(common)/len(union),open_path=int(ok))
    if not ok:
        return rows,None
    path = paths[1]
    # Orient an otherwise undirected chain using its endpoint observations.
    if tuple(x[path[0]].tolist())>tuple(x[path[-1]].tolist()):
        path = path[::-1]
    return rows,torch.as_tensor(path.copy(),dtype=torch.long,device=x.device)


def inspect(x):
    """Per-metric rows. Jaccard uses ridge .02. Consensus excludes the raw control."""
    return _audit(x)[0]


def order(x):
    """Indices of the accepted chain, or None if the screen fails."""
    return _audit(x)[1]
