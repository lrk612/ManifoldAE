"""Select the smallest cycle-error margin preserving the observed training cover."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from scipy.sparse.csgraph import connected_components

from pilot import ROOT
from admission import audit
from cycle_metric import variants
from cycle_metric_eval import run
from prior import graph
from report import table
from verify import encode


def pieces(adj,s):
    """Component count and mass off the largest component, per expert on A and U."""
    masks = (s>=s.amax(1,keepdim=True),s>s.amax(1,keepdim=True)-.5)
    values = []
    for mask in masks:
        for use in mask.T.cpu().numpy():
            if not use.any():
                return None
            n,idx = connected_components(adj[use][:,use],directed=False)
            values.append((n,len(idx)-np.bincount(idx).max()))
    return np.asarray(values)


@torch.no_grad()
def select(net,x,dest):
    adj,_ = graph(x.cpu().numpy(),8)
    base = copy.deepcopy(net).cpu().double().eval()
    pts = x.double().cpu()
    h = encode(base,pts)
    old = pieces(adj,base.moe.gate(h))
    if old is None:
        raise ValueError('Empty chart in original model.')
    trial = variants(net,x)['margin']
    work = copy.deepcopy(trial).cpu().double()
    log = []
    for i in range(17):
        work.moe.gate.cut = i/4
        group = pieces(adj,work.moe.gate(h))
        ok = group is not None and (group<=old).all()
        row = dict(cut=i/4,threshold=i/4*.0125,graph_ok=int(ok),accepted=None,
                   components=None if group is None else int(group[:,0].sum()),
                   outside=None if group is None else int(group[:,1].sum()),selected=0)
        log.append(row)
        if ok:
            checks = audit(work,pts,2)
            row['accepted'] = sum(r['accepted'] for r in checks)
            if row['accepted']==len(checks):
                trial.moe.gate.cut = i/4
                row['selected'] = 1
                break
    else:
        trial = copy.deepcopy(net)
        log.append(dict(cut='base',threshold=None,graph_ok=1,selected=1))
    print('selection',log[-1],flush=True)
    table(dest/'selection.csv',log)
    return {'base':net,'guarded':trial}


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('ks','lorenz'))
    p.add_argument('tag')
    p.add_argument('start')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--seeds',type=int,nargs='+',default=[20261219,20261220,20261221])
    p.add_argument('--sample',action='store_true')
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args(),select)
