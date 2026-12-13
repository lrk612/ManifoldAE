"""Audit training points and unordered pairs within each inferred chart, without fitting."""
import argparse

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
import torch

from pilot import OUT, SYSTEMS, load, prepare, neighbors
from verify import encode
from report import table


def radius(x):
    return np.sqrt(np.square(x-x.mean(0)).sum(1).mean())


def pairs(x,z,r,good,near,block=128):
    """Distances are normalized by chart RMS radii. Count each (chart, i<j) once."""
    sx,sz = radius(x),radius(z)
    for start in range(0,len(x),block):
        sl = slice(start,start+block)
        dx = cdist(x[sl],x)
        i,j = np.where(np.triu(dx>1.e-12,k=start+1))
        if not len(i):
            continue
        dist = dx[i,j]
        rho = cdist(r[sl],r)[i,j]/dist
        ratio = cdist(z[sl],z)[i,j]*sx/(dist*sz) if sz>0 else np.zeros_like(dist)
        i += start
        bad = rho>=1
        compressed = ratio<.1
        far = ~near[sl].toarray()[i-start,j]
        yield dict(pairs=len(i),compressed=compressed.sum(),conflicts=bad.sum(),
                   conflicts_far=(bad&far).sum(),conflicts_compressed=(bad&compressed).sum(),
                   conflicts_both_ok=(bad&good[i]&good[j]).sum(),
                   compressed_far=(compressed&far).sum(),min_ratio=ratio.min(),max_secant=rho.max())


@torch.no_grad()
def audit(net,x,nn=40):
    """CPU float64. 'Replacement' is a diagnostic oracle, never a routing rule."""
    n = len(x)
    if not 0<nn<n:
        raise ValueError('Require 0 < nn < sample count.')
    near = neighbors(x,nn).numpy()
    graph = csr_matrix((np.ones(near.size,bool),(np.arange(n).repeat(nn),near.ravel())),shape=(n,n))
    graph = graph.maximum(graph.T)
    h = torch.cat([encode(net,pts) for pts in x.split(512)])
    logits = net.moe.gate(h).numpy()
    support = logits.max(1,keepdims=True)-logits<.5
    raw = x.numpy()
    scale = radius(raw)
    if not scale>0 or not np.isfinite(logits).all():
        raise ValueError('Invalid observations or gate.')
    errors = np.empty_like(logits)
    parts = []
    for k,exp in enumerate(net.moe.experts):
        f,z = exp(h)
        residual = net.autoencoder.decode(f).numpy()-raw
        if not np.isfinite(residual).all() or not torch.isfinite(z).all():
            raise FloatingPointError(f'Invalid expert {k}.')
        errors[:,k] = np.linalg.norm(residual,axis=1)/scale
        ids = np.flatnonzero(support[:,k])
        if len(ids)>1:
            parts.extend(pairs(raw[ids],z.numpy()[ids],residual[ids],errors[ids,k]<=.05,
                               graph[ids][:,ids]))
    owner = errors[np.arange(n),logits.argmax(1)]
    good = errors<=.05
    failed = owner>.05
    replaced = failed&good.any(1)
    row = dict(points=n,K=len(net.moe.experts),nn=nn,owner_bad=failed.sum(),
               no_expert=(~good.any(1)).sum(),replacement=replaced.sum(),
               replacement_rate=replaced.sum()/failed.sum() if failed.any() else None,
               replacement_in_support=(failed&(support&good).any(1)).sum(),
               bad_supported=(support&~good).sum(),owner_max=owner.max(),
               support_max=errors[support].max())
    if not parts:
        raise ValueError('No distinct supported pairs.')
    for key in parts[0]:
        reduce = {'min_ratio':min,'max_secant':max}.get(key,sum)
        row[key] = reduce(p[key] for p in parts)
    return row


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('names',nargs='+',choices=SYSTEMS)
    args = p.parse_args()
    torch.set_num_threads(1)
    folder = OUT/'secant_audit'/args.tag
    folder.mkdir(parents=True,exist_ok=True)
    for name in args.names:
        dest = folder/f'{name}.csv'
        if dest.exists():
            raise FileExistsError(dest)
        model = load(name,args.tag).double().eval()
        seed = getattr(model,'data_seed',1)
        x = prepare(name,seed)[1].double()
        row = dict(tag=args.tag,name=name,data_seed=seed,**audit(model,x))
        print(row,flush=True)
        table(dest,[row])
