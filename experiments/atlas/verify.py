"""Test each chart on secants and every observed three-way overlap."""
import argparse
import csv
from itertools import combinations, permutations

import numpy as np
import torch
from scipy.spatial.distance import cdist

from pilot import OUT, SHAPES, load
from topology import _mesh, ManifoldDataset


def worst_secant(points, errors, chunk=384):
    """All distinct pairs, in blocks to avoid quadratic memory."""
    x, r = points.numpy(), errors.numpy()
    largest = 0.
    for first in range(0, len(x), chunk):
        last = first+chunk
        dist = cdist(x[first:last],x)
        err = cdist(r[first:last],r)
        ratio = np.divide(err,dist,out=np.zeros_like(err),where=dist>1e-12)
        largest = max(largest,float(ratio.max()))
    return largest


def encode(net, x):
    return net.autoencoder.encode(.99*x,x.new_full((len(x),1),.99))


def probabilities(moe,logits):
    # Keep raw scores for all domain and adjacency diagnostics.
    return moe.probabilities(logits) if hasattr(moe,'probabilities') else logits.softmax(1)


def evaluate(net, x, margin=.5):
    """Coordinates can have different scales. Compare both paths after decoding."""
    base = net.autoencoder
    experts = net.moe.experts
    radius = (x-x.mean(0)).square().sum(1).mean().sqrt()
    h = torch.cat([encode(net,v) for v in x.split(2048)])
    logits = net.moe.gate(h)
    use = (logits.amax(1,keepdim=True)-logits)<margin
    def reconstruct(k, points):
        return base.decode(experts[k](encode(net,points))[0])
    bounds = []
    for k in range(len(experts)):
        pts = x[use[:,k]]
        if len(pts)>1:
            residual = torch.cat([reconstruct(k,v)-v for v in pts.split(2048)])
            bounds.append(worst_secant(pts,residual))
    discrepancies, latent, alignment = [], [], []
    scales = {}
    def code(k, points):
        return experts[k].encoder(encode(net,points))
    def code_scale(k):
        if k not in scales:
            z = experts[k].encoder(h[use[:,k]])
            scales[k] = (z-z.mean(0)).square().sum(1).mean().sqrt().clamp_min(1e-12)
        return scales[k]
    observed = 0
    triple = use.sum(1)>=3
    if triple.any():
        for group in combinations(torch.where(use[triple].any(0))[0].tolist(),3):
            pts = x[use[:,group].all(1)]
            if not len(pts):
                continue
            observed += 1
            for i,j,k in permutations(group):
                for block in pts.split(2048):
                    source = reconstruct(i,block)
                    zk = code(k,source)
                    through = code(k,reconstruct(j,source))
                    latent.append((zk-through).norm(dim=-1)/code_scale(k))
                    alignment.append((zk-code(k,block)).norm(dim=-1)/code_scale(k))
                    direct = base.decode(experts[k].decoder(zk))
                    via = base.decode(experts[k].decoder(through))
                    discrepancies.append((direct-via).norm(dim=-1)/radius)
    values = torch.cat(discrepancies) if discrepancies else None
    return dict(active=len(bounds), margin=margin, samples=len(x),
                max_secant=max(bounds) if bounds else None,
                failed_secants=sum(b>=1 for b in bounds),
                triple_groups=observed,triple_points=int(triple.sum()),
                cocycle_p95=float(values.quantile(.95)) if values is not None else None,
                cocycle_max=float(values.max()) if values is not None else None,
                latent_max=float(torch.cat(latent).max()) if latent else None,
                alignment_max=float(torch.cat(alignment).max()) if alignment else None)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tags',nargs='+')
    p.add_argument('--names',nargs='+',choices=SHAPES,default=SHAPES)
    p.add_argument('--n',type=int,default=96)
    p.add_argument('--margin',type=float,default=.5)
    cfg = p.parse_args()
    torch.set_num_threads(1)
    with torch.no_grad():
        for tag in cfg.tags:
            rows = []
            for name in cfg.names:
                model = load(name,tag).double().eval()
                mesh = _mesh(name,cfg.n**2 if name=='circle' else cfg.n)
                pr = ManifoldDataset(name,high_dim=64,seed=1).projection_matrix
                points = torch.from_numpy(mesh[0]@pr.T)
                row = dict(tag=tag,name=name,**evaluate(model,points,cfg.margin))
                print(row,flush=True)
                rows.append(row)
            path = OUT/tag/f'compatibility_{cfg.n}_{cfg.margin:g}.csv'
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('w',newline='') as stream:
                writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
