"""Pair targeted training edges with distinct unflagged edges for the same k -> j."""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


@torch.no_grad()
def match(ids,points,edge_s,edge_e,source,dest,left,blocked):
    """Return target row indices, control left-frame IDs and aggregate balance checks."""
    def array(x):
        return x.detach().cpu().numpy()

    edges,k,j,target = map(array,(ids,source,dest,left))
    n = len(target)
    # Exclude both sides of every conflict, plus any edge sharing an endpoint.
    used = np.union1d(array(blocked),target)
    pool = np.flatnonzero(~np.isin(edges,(used[:,None]+np.arange(-1,2)).ravel()))
    names = ('cost','source_error','dest_error','length')
    info = dict(requested=n,eligible=len(pool),matched=0,coverage=0.,owner_match=0,fit_match=0)
    for key in names:
        info[key+'_smd'] = info[key+'_mae'] = 0.
    empty = ids.new_empty(0,dtype=torch.long)
    if not n or not len(pool):
        return empty,empty,info

    pos = np.searchsorted(edges,target)
    if (pos>=len(edges)).any() or not np.array_equal(edges[pos],target) or (k==j).any():
        raise ValueError('Invalid target edge or expert assignment.')
    s,e = map(array,(edge_s,edge_e))
    maximum = s.max(2)
    owner = s[:,s.shape[1]//2].argmax(1)
    length = array((points[ids+1]-points[ids]).norm(dim=1))
    worst = e.max(1)
    # One column per eligible edge, shared even across distinct expert pairs.
    # Private dummy columns allow incomplete matching if a source has no support.
    cost = np.full((n,len(pool)+n),np.inf)
    details = []
    for src,dst in np.unique(np.stack((k,j),1),axis=0):
        row = np.flatnonzero((k==src)&(j==dst))
        col = np.flatnonzero(((maximum[pool]-s[pool,:,src])<.5).any(1))
        if not len(col):
            continue
        price = (np.maximum(maximum,.5+s[:,:,src])-s[:,:,dst]).max(1)
        X = np.column_stack((price,worst[:,src],worst[:,dst],length))
        flags = np.column_stack((owner==src,worst[:,dst]<=.05))
        a,b = pos[row],pool[col]
        scale = X[np.r_[a,b]].std(axis=0).clip(min=1.e-12)
        # Each binary mismatch costs as much as two standard deviations.
        D = cdist(X[a]/scale,X[b]/scale,'sqeuclidean')
        D += 4.*cdist(flags[a],flags[b],'sqeuclidean')
        cost[np.ix_(row,col)] = D
        details.append((row,X,flags))

    # Missing a pair costs more than any possible total among real assignments.
    bound = np.max(cost,where=np.isfinite(cost),initial=0.)
    cost[np.arange(n),len(pool)+np.arange(n)] = (n+1)*(bound+1.)
    _,assigned = linear_sum_assignment(cost)
    keep = np.flatnonzero(assigned<len(pool))
    if not len(keep):
        return empty,empty,info
    controls = pool[assigned[keep]]
    lhs,rhs,flags_ok = [],[],[]
    for row,X,flags in details:
        a = row[assigned[row]<len(pool)]
        b = pool[assigned[a]]
        lhs.append(X[pos[a]])
        rhs.append(X[b])
        flags_ok.append(flags[pos[a]]==flags[b])
    x,y = np.concatenate(lhs),np.concatenate(rhs)
    same = np.concatenate(flags_ok).sum(0)
    info.update(matched=len(keep),coverage=len(keep)/n,owner_match=int(same[0]),fit_match=int(same[1]))
    sd = np.sqrt(.5*(x.var(0)+y.var(0))).clip(min=1.e-12)
    for i,key in enumerate(names):
        diff = x[:,i]-y[:,i]
        info[key+'_smd'] = float(diff.mean()/sd[i])
        info[key+'_mae'] = float(np.abs(diff).mean())
    return ids.new_tensor(keep,dtype=torch.long),ids.new_tensor(edges[controls],dtype=torch.long),info
