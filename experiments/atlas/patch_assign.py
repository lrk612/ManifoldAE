"""Lexicographic edge assignment with forbidden same-chart pairs."""
import time

import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import coo_matrix


def indices(values,limits):
    a = np.asarray(values)
    if a.shape==(0,):
        return np.empty((0,len(limits)),dtype=np.int64)
    if (a.ndim!=2 or a.shape[1]!=len(limits) or a.dtype.kind not in 'iu'
            or (a<0).any() or (a>=limits).any()):
        raise ValueError('Invalid edge or expert indices.')
    return a.astype(np.int64,copy=False)


def greedy(cost,conflicts):
    """Feasible incumbent only. Give the most restricted edges first choice."""
    available = cost.copy()
    labels = np.full(len(cost),-1,dtype=np.int64)
    adj = {}
    for i,j,k in conflicts:
        adj.setdefault((i,k),[]).append(j)
        adj.setdefault((j,k),[]).append(i)
    for i in np.argsort(np.isfinite(cost).sum(1),kind='stable'):
        k = available[i].argmin()
        if np.isfinite(available[i,k]):
            labels[i] = k
            available[adj.get((i,k),[]),k] = np.inf
    return labels


def solve(cost,conflicts,neighbors,penalty=.05):
    """Return one label per edge (-1 unassigned) and numerical solver diagnostics.

    Each neighbor row costs penalty iff both labels are present and different.
    A status of -1 means the stage was skipped. Otherwise use SciPy MILP status.
    Both stages share a 60 second time allowance.
    """
    end = time.monotonic()+60.
    cost = np.array(cost,dtype=np.float64,copy=True)
    if (cost.ndim!=2 or not cost.shape[1] or np.isnan(cost).any() or (cost<0).any()
            or not np.isfinite(penalty) or penalty<0):
        raise ValueError('Expected nonnegative costs or +inf and a finite nonnegative penalty.')
    n,K = cost.shape
    a,b,c = indices(conflicts,(n,n,K)).T
    u,v = indices(neighbors,(n,n)).T
    cost[a[a==b],c[a==b]] = np.inf
    valid = np.isfinite(cost)
    keep = (a!=b)&valid[a,c]&valid[b,c]
    a,b,c = a[keep],b[keep],c[keep]
    i,k = np.where(valid)
    m = len(i)
    ids = np.full((n,K),-1,dtype=np.int64)
    ids[i,k] = np.arange(m)
    cap = int(valid.any(1).sum())
    labels = greedy(cost,zip(a,b,c))
    def measure(y):
        used = y>=0
        changes = int((used[u]&used[v]&(y[u]!=y[v])).sum())
        value = float(cost[used,y[used]].sum())
        return int(used.sum()),changes,value,value+changes*penalty

    def stage(covered=None):
        # Binary x_ik for available assignments. Continuous drop_i = 1 - sum_k x_ik.
        x = np.arange(m)
        d = np.arange(n)
        h = n+np.arange(len(a))
        rows = [i,d,h,h]
        cols = [x,m+d,ids[a,c],ids[b,c]]
        weights = [np.ones(len(r)) for r in rows]
        lo = np.r_[np.ones(n),np.full(len(a),-np.inf)]
        hi = np.ones(len(lo))
        obj = np.r_[np.zeros(m),np.ones(n)]
        if covered is not None:
            # Fix the primary optimum. One continuous t_uv per adjacent pair.
            rows.append(np.full(n,len(lo)))
            cols.append(m+d)
            weights.append(np.ones(n))
            lo,hi = np.r_[lo,n-covered],np.r_[hi,n-covered]
            use = (u!=v)&valid[u].any(1)&valid[v].any(1)&(penalty>0)
            p,q = u[use],v[use]
            # t_uv >= x_uk - x_vk - drop_v. Missing choices have coefficient zero.
            edge,chart = np.where(valid[p])
            h = len(lo)+np.arange(len(edge))
            left,right = ids[p[edge],chart],ids[q[edge],chart]
            take = right>=0
            rows.extend((h,h[take],h,h))
            cols.extend((left,right[take],m+q[edge],m+n+edge))
            weights.extend((np.ones(len(h)),-np.ones(take.sum()),-np.ones(len(h)),-np.ones(len(h))))
            lo = np.r_[lo,np.full(len(h),-np.inf)]
            hi = np.r_[hi,np.zeros(len(h))]
            obj = np.r_[cost[i,k],np.zeros(n),np.full(len(p),penalty)]
            # Keep small, uniformly scaled costs above solver tolerances.
            if obj.max()>0:
                obj = (obj/obj.max())*100.
        A = coo_matrix((np.concatenate(weights),(np.concatenate(rows),np.concatenate(cols))),
                       shape=(len(lo),len(obj))).tocsc()
        left = end-time.monotonic()
        if left<=0:
            return -1,None
        result = milp(obj,integrality=np.arange(len(obj))<m,bounds=Bounds(0.,1.),
                      constraints=LinearConstraint(A,lo,hi),
                      options=dict(time_limit=left,mip_rel_gap=0.))
        if result.x is None:
            return int(result.status),None
        x = result.x[:m]
        on = x>.5
        y = np.full(n,-1,dtype=np.int64)
        y[i[on]] = k[on]
        if (not np.all(np.abs(x-on.astype(float))<1.e-5) or (y>=0).sum()!=on.sum()
                or ((y[a]==c)&(y[b]==c)).any() or (covered is not None and on.sum()!=covered)):
            raise ArithmeticError('Invalid MILP assignment.')
        return int(result.status),y

    first = second = -1
    exact = int((labels>=0).sum())==cap
    if not exact:
        first,candidate = stage()
        if candidate is not None and measure(candidate)[0]>=measure(labels)[0]:
            labels = candidate
            exact = first==0 or measure(labels)[0]==cap
    count,changes,value,total = measure(labels)
    optimal = count==cap and (not penalty or not changes) and np.all(
        cost[labels>=0,labels[labels>=0]]==cost.min(1)[labels>=0])
    if exact and not optimal:
        second,candidate = stage(count)
        if candidate is not None and measure(candidate)[-1]<=total:
            labels = candidate
            optimal = second==0
    count,changes,value,total = measure(labels)
    return labels,dict(covered=count,dropped=n-count,changes=changes,cost=value,objective=float(total),
                       coverage_optimal=int(exact),optimal=int(optimal),
                       coverage_status=first,cost_status=second)
