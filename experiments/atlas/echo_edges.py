"""Paired routing checks on fixed observations, edges and independent expert errors."""
import numpy as np
import torch
from scipy.sparse import csr_matrix,triu

from sector_split_eval import components,graph


def domains(adj,mask):
    # Restrict the original graph, even for tiny disconnected components.
    active = count = outside = 0
    for column in mask.T:
        if column.any():
            parts,largest = components(adj,torch.from_numpy(column))
            active += 1
            count += parts
            outside += int(column.sum())-largest
    return dict(active=active,components=count,off_main=outside)


def evaluate(adj,i,j,err,scores):
    owner = scores.argmax(1)
    band = scores.max(1,keepdims=True)-scores<.5
    valid = band & (err<=.05)
    bad = err[np.arange(len(err)),owner]>.05
    left,right = owner[i],owner[j]
    switch = left!=right
    # Evaluate both winners at both ends without materializing an edges x K array.
    worst = np.maximum(np.maximum(err[i,left],err[j,left]),np.maximum(err[i,right],err[j,right]))
    fail = worst>.05
    inside = band[i,right]&band[j,left]
    stats = dict(covered=valid.any(1).sum(),overlap=(band.sum(1)>1).sum(),
                 double_ok=(valid.sum(1)>1).sum(),points=band.sum(),bad=bad.sum(),
                 switches=switch.sum(),fail=(switch&fail).sum(),inside=(switch&inside).sum())
    for label,mask in [('top',owner[:,None]==np.arange(scores.shape[1])),('band',band)]:
        stats.update({label+'_'+k:v for k,v in domains(adj,mask).items()})
    return owner,bad,switch,fail,dict({k:int(v) for k,v in stats.items()},
                                    worst=float(worst[switch].max(initial=0.)))


def build(x,tracks=0):
    """Reuse a fixed 8NN graph across multiple score comparisons on the same x."""
    n = len(x)
    if x.ndim!=2 or n<2 or tracks<0 or (tracks and (n%tracks or n//tracks<2)):
        raise ValueError('Expected complete paths with at least two observations')
    # graph uses a single-worker cKDTree. Fewer than nine points form a clique.
    adj = graph(x.detach().cpu()) if n>8 else csr_matrix(np.ones((n,n),np.int8))
    if tracks:
        i = np.arange(n).reshape(tracks,-1)[:,:-1].ravel()
        j = i+1
    else:
        edges = triu(adj.maximum(adj.T),k=1,format='coo')
        i,j = edges.row,edges.col

    def compare_graph(errors,before,after,*,previous=None):
        err,a,b = [t.detach().cpu().numpy() for t in (errors,before,after)]
        if (err.ndim!=2 or len(err)!=n or not err.shape[1] or (err<0).any() or
                any(t.shape!=err.shape or not np.isfinite(t).all() for t in (err,a,b))):
            raise ValueError('Mismatched or invalid scores and expert errors')
        left = err if previous is None else previous.detach().cpu().numpy()
        if left.shape!=err.shape or not np.isfinite(left).all() or (left<0).any():
            raise ValueError('Mismatched errors for the original network')
        p,u,s,f,old = evaluate(adj,i,j,left,a)
        q,v,t,g,new = evaluate(adj,i,j,err,b)
        row = dict(n=n,k=err.shape[1],tracks=tracks,edges=len(i),
                   unavailable=int((err>.05).all(1).sum()),changed=int((p!=q).sum()),
                   rescued=int((u&~v).sum()),damaged=int((~u&v).sum()))
        for prefix,record in [('before',old),('after',new)]:
            row.update({prefix+'_'+k:value for k,value in record.items()})
        # If one arm does not switch, test its single owner at both endpoints.
        for key,mask in [('both',s&t),('left',s&~t),('right',~s&t),('neither',~s&~t),
                         ('union',s|t),('all',np.ones_like(s))]:
            row[key+'_edges'] = int(mask.sum())
            row[key+'_before_fail'] = int((mask&f).sum())
            row[key+'_after_fail'] = int((mask&g).sum())
            row[key+'_rescued'] = int((mask&f&~g).sum())
            row[key+'_damaged'] = int((mask&~f&g).sum())
        return row
    return compare_graph


def compare(x,errors,before,after,tracks=0):
    """With tracks=0 use unique undirected 8NN edges, otherwise use consecutive frames."""
    return build(x,tracks)(errors,before,after)
