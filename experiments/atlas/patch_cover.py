"""Maximum parent coverage with one allowed expert per retained child."""
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import coo_matrix


def peel(valid,live,i,j,k):
    """Fix any child having a free color, without deciding its parent's coverage."""
    n = len(live)
    # An edge blocks a color until its last incident conflict has disappeared.
    degree = np.zeros(valid.shape,dtype=np.int32)
    np.add.at(degree,(i,k),1)
    np.add.at(degree,(j,k),1)
    core = live & (np.count_nonzero(degree,1)==valid.sum(1))
    src = np.r_[i,j]
    order = src.argsort()
    dst = np.r_[j,i][order]
    color = np.r_[k,k][order]
    count = np.bincount(src,minlength=n)
    ptr = np.r_[0,count.cumsum()]
    stack = np.flatnonzero((count>0)&~core).tolist()
    while stack:
        a = stack.pop()
        for r in range(ptr[a],ptr[a+1]):
            b,c = dst[r],color[r]
            if core[b]:
                degree[b,c] -= 1
                if degree[b,c]==0:
                    core[b] = False
                    stack.append(b)
    return core


def cover(valid,parents,conflicts):
    """Return feasible coverage and an upper bound. Status -1 means no MILP needed."""
    valid = np.asarray(valid).copy()
    parents = np.asarray(parents)
    conflicts = np.asarray(conflicts)
    if valid.ndim!=2 or valid.dtype.kind!='b' or not valid.shape[1]:
        raise ValueError('Expected a boolean child by expert matrix.')
    n,K = valid.shape
    if (parents.shape!=(n,) or parents.dtype.kind not in 'iu'
            or (parents<0).any() or (parents>=n).any()):
        raise ValueError('Invalid parent indices.')
    parents = parents.astype(np.int64,copy=False)
    sizes = np.bincount(parents)
    if (sizes==0).any():
        raise ValueError('Parent numbering must be dense.')
    P = len(sizes)
    if conflicts.shape==(0,):
        conflicts = np.empty((0,3),dtype=np.int64)
    if (conflicts.ndim!=2 or conflicts.shape[1]!=3 or conflicts.dtype.kind not in 'iu'
            or (conflicts<0).any() or (conflicts>=[n,n,K]).any()):
        raise ValueError('Invalid conflict triple.')
    a,b,c = conflicts.astype(np.int64,copy=False).T
    # Self-conflicts exclude one color. Sibling conflicts must stay in the problem.
    valid[a[a==b],c[a==b]] = False
    forced = np.zeros(P,dtype=bool)
    forced[parents[~valid.any(1)]] = True
    cap = P-int(forced.sum())
    live = ~forced[parents]
    use = live[a]&live[b]&valid[a,c]&valid[b,c]
    a,b,c = a[use],b[use],c[use]
    core = peel(valid,live,a,b,c)
    use = core[a]&core[b]
    a,b,c = a[use],b[use],c[use]
    N = int(core.sum())
    p,group = np.unique(parents[core],return_inverse=True)
    G = len(p)
    info = dict(parents=P,forced=P-cap,core_children=N,core_parents=G,core_conflicts=len(a))
    if not N:
        return dict(**info,covered=cap,dropped=P-cap,upper=cap,optimal=1,status=-1)

    # For each remaining child sum(x_ik) = y_parent. Binary x forces y to be binary.
    row,k = np.where(valid[core])
    M = len(row)
    index = np.full((N,K),-1,dtype=np.int64)
    index[row,k] = np.arange(M)
    rank = core.cumsum()-1
    left,right = index[rank[a],c],index[rank[b],c]
    h = N+np.arange(len(a))
    rows = np.r_[row,np.arange(N),h,h]
    cols = np.r_[np.arange(M),M+group,left,right]
    values = np.r_[np.ones(M),-np.ones(N),np.ones(2*len(a))]
    A = coo_matrix((values,(rows,cols)),shape=(N+len(a),M+G)).tocsc()
    bounds = np.r_[np.zeros(N),np.ones(len(a))]
    constraint = LinearConstraint(A,np.zeros(len(bounds)),bounds)
    result = milp(np.r_[np.zeros(M),-np.ones(G)],integrality=np.arange(M+G)<M,
                  bounds=Bounds(0.,1.),constraints=constraint,
                  options=dict(time_limit=60.,mip_rel_gap=0.))
    # Dropping the whole core is always a feasible fallback.
    covered = cap-G
    if result.x is not None:
        x = (result.x>.5).astype(np.int64)
        if (not np.all(np.abs(result.x-x)<1.e-5) or ((A@x)!=0)[:N].any()
                or (x[left]+x[right]>1).any()):
            raise ArithmeticError('Invalid grouped coverage incumbent.')
        covered += int(x[M:].sum())
    exact = covered==cap or (result.status==0 and result.x is not None)
    return dict(**info,covered=covered,dropped=P-covered,upper=covered if exact else cap,
                optimal=int(exact),status=int(result.status))
