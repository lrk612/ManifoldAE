"""Change only the MDS target at fixed chart support, minibatches and gate."""
import math

import numpy as np
from scipy.sparse import triu
from scipy.sparse.csgraph import dijkstra,minimum_spanning_tree
import torch

from pair_eval import adjacency,groups,run
from pair_kernel import readout
from pair_model import arguments,restore
from pair_pool import pool
from pair_probe import paired
from pair_slope import fit as refit
from pair_train import train,transform
from pilot import OUT
from prior import embedding,graph
from report import table


def prune(adj,ratio=4.):
    """Retain a connected core and reject long edges with large detours on it."""
    tree = minimum_spanning_tree(adj)
    if tree.nnz!=adj.shape[0]-1:
        raise ValueError('Expected a connected graph.')
    radius = float(tree.data.max())
    core = adj.copy()
    core.data[core.data>radius] = 0.
    core.eliminate_zeros()
    edges = triu(adj,1,format='coo')
    keep = edges.data>radius
    i,j,d = (v[keep] for v in (edges.row,edges.col,edges.data))
    drop = np.zeros(len(i),dtype=bool)
    for start in range(0,len(i),256):
        ix = slice(start,start+256)
        src,inv = np.unique(i[ix],return_inverse=True)
        shortest = dijkstra(core,indices=src,limit=ratio*d[ix].max())
        drop[ix] = shortest[inv,j[ix]]>ratio*d[ix]
    revised = adj.copy()
    if drop.any():
        revised[i[drop],j[drop]] = revised[j[drop],i[drop]] = 0.
        revised.eliminate_zeros()
    return revised,radius,i[drop],j[drop]


def target(p,adj):
    """Reject an edit that disconnects any of the original training charts."""
    ref = torch.zeros_like(p.ref)
    for k,c in enumerate(p.anchors):
        ids = np.flatnonzero(p.weight[:,k].cpu().numpy()>0)
        found,y = embedding(adj,ids,c,p.d)
        if len(found)!=len(ids):
            return None
        ref[found,k] = torch.as_tensor(y,device=ref.device,dtype=ref.dtype)
    return ref


def compare(cfg):
    folder = OUT/cfg.tag
    dest = folder/'edges.csv'
    if dest.exists() or (folder/'shortcut.csv').exists():
        raise FileExistsError(folder)
    p = pool(cfg)
    adj,_ = graph((p.a@p.axes0).cpu().double().numpy(),p.degree)
    if not torch.equal(target(p,adj),p.ref):
        raise ValueError('Could not reproduce baseline MDS.')
    new,radius,i,j = prune(adj)
    revised = target(p,new) if len(i) else p.ref
    apply = revised is not None and not torch.equal(revised,p.ref)
    record = dict(edges=adj.nnz//2,radius=radius,dropped=len(i),
                  connected=int(revised is not None),changed=int(apply))
    if cfg.name=='lo' and len(i):
        # Frame order is only inspected after the graph decision.
        a,b = p.order.cpu().numpy()[i],p.order.cpu().numpy()[j]
        record.update(max_span=int(abs(a-b).max()),first=int(min(a[0],b[0])),
                      second=int(max(a[0],b[0])))
    _,factor = groups(cfg,p)
    rows = []
    idx = p.order.argsort()
    for label,z in [('original',p.ref),('filtered',revised if apply else p.ref)]:
        r = adjacency(p.raw,p.scores[idx],z[idx],factor/math.sqrt(p.raw.shape[1]))
        rows.append(dict(variant=label,**record,**r))
    table(dest,rows)
    print(rows,flush=True)
    if not apply:
        return
    p.ref = revised
    cfg.modes = ['distance','direction','point']
    if cfg.name in ('lo','cylinder'):
        cfg.modes += ['quad','quad_slope']

    def fit(p,cfg,mode,folder):
        if mode.startswith('quad'):
            return refit(p,cfg,mode,folder)
        net = restore(p,cfg,mode,folder)
        h = transform(p,cfg.features)[2]
        with torch.enable_grad():
            net.moe = train(p,h,mode,cfg.steps,cfg.seed)
        paired(dict(old=restore(p,cfg,mode,folder),new=net))
        return readout(net,p)
    run(cfg,fit,'shortcut',p)


if __name__=='__main__':
    compare(arguments())
