"""Local graph supervision for the gate. Only an unordered observation matrix is used."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, connected_components


def graph(x, k):
    count = len(x)
    if x.ndim!=2 or not 0<k<count or not np.isfinite(x).all():
        raise ValueError('Expected N finite observations and 0 < nn < N.')
    dist,j = cKDTree(x).query(x,k=k+1)
    distances = np.maximum(dist[:,1:],1e-10)
    rows = np.repeat(np.arange(count), k)
    adj = csr_matrix((distances.ravel(), (rows, j[:,1:].ravel())),shape=(count,count))
    adj = adj.maximum(adj.T)
    return adj, j[:,1:]


def farthest(metric, n, start):
    ids = []
    nearest = np.full(n,np.inf)
    idx = start
    while True:
        ids.append(idx)
        column = metric(idx)
        yield column
        nearest = np.minimum(nearest,column)
        nearest[ids] = -1
        idx = int(nearest.argmax())


def centers(x, adj, k, seed, euclidean):
    def metric(i):
        if euclidean:
            return np.linalg.norm(x[i]-x,axis=-1)
        return dijkstra(adj,indices=i)
    start = np.random.default_rng(seed).integers(len(x))
    gen = farthest(metric,len(x),start)
    dist = np.stack([next(gen) for _ in range(k)],axis=1)
    # One Lloyd update uses a point near the extrinsic centroid of each cell.
    # Constrain that representative to lie inside its own cell.
    for _ in range(5):
        ids = dist.argmin(1)
        new = []
        for i in range(k):
            cell = np.flatnonzero(ids==i)
            if not len(cell):
                raise ValueError('Empty cell. Check duplicate observations or reduce K.')
            med = np.linalg.norm(x[cell]-x[cell].mean(axis=0),axis=1).argmin()
            new.append(cell[med])
        dist = np.stack([metric(i) for i in new],axis=1)
    return dist, new


def embedding(adj, ids, center, d):
    # Local landmark MDS. Fit a frame orientation with the graph only.
    sub = adj[ids][:,ids]
    components,labels = connected_components(sub)
    origin = np.searchsorted(ids,center)
    ls = np.flatnonzero(labels==labels[origin])
    if len(ls) <= d:
        raise ValueError('Insufficient connected samples for a d-dimensional chart.')
    region = sub[ls][:,ls]
    nearest = farthest(lambda i: dijkstra(region,indices=i),len(ls),np.searchsorted(ls,origin))
    m = min(12*d,len(ls))
    dist = np.stack([next(nearest) for _ in range(m)],axis=0)
    rows = dist.argmin(1)
    gram = -.5*dist.T**2
    gram -= gram[rows].mean(0,keepdims=True)
    gram -= gram.mean(1,keepdims=True)
    e,q = np.linalg.eigh(gram[rows])
    y = gram@q[:,-d:]/np.sqrt(e[-d:].clip(1e-7))
    scale = np.sqrt(np.mean(np.sum((y-y.mean(0))**2,axis=1)))
    if not np.isfinite(scale) or scale<=1e-10:
        raise ValueError('Degenerate MDS coordinates in this chart.')
    return ids[ls], (y-y.mean(0))/scale


def prior(x, d, k, nn, seed, euclidean=False, spread=1., anchors=None):
    adj,nbr = graph(x,nn)
    if connected_components(adj,return_labels=False)>k:
        raise ValueError('More connected components than available experts')
    if anchors is None:
        dist,anchors = centers(x,adj,k,seed,euclidean)
    else:
        if euclidean or len(set(anchors))!=k or len(anchors)!=k or min(anchors)<0 or max(anchors)>=len(x):
            raise ValueError('Expected distinct graph centers within the training set.')
        dist = dijkstra(adj,indices=anchors).T.copy()
    nearest = dist.min(1)
    scale = np.quantile(nearest,.90)
    if scale<=1e-10 or not np.isfinite(scale):
        raise ValueError('Degenerate cover scale. Check disconnected or repeated data.')
    gap = (dist-nearest[:,None])/scale
    target = -gap*12/spread
    support = np.clip(2-gap*6/spread,0,1)
    z = np.zeros((len(x),k,d))
    valid = np.zeros((len(x),k))
    for i,c in enumerate(anchors):
        ids = np.flatnonzero(support[:,i]>0)
        indices, zi = embedding(adj,ids,c,d)
        z[indices,i] = zi
        valid[indices,i] = 1.
    print('PRIOR', np.bincount(dist.argmin(1)), 'gap',round(float(scale),3),
          'support',support.sum(0).round().astype(int), 'MDS',valid.sum(0).astype(int),flush=True)
    return nbr, target, support, z, valid
