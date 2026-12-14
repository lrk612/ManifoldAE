"""Curvature baseline on parameter meshes. No fitted model or chart assignments."""
import argparse

import numpy as np
from scipy.spatial import cKDTree
import torch

from pilot import OUT,SHAPES,prepare
from rank_core import frames,geometry
from report import table
from topology import _mesh


SCALES = (.04,.12)


def local_pairs(x,count=1024,seed=501):
    """Same anchors at both scales, one partner per annulus, no reversed duplicates."""
    if x.ndim!=2 or not 0<count<=len(x):
        raise ValueError('Invalid anchor count.')
    cloud = x.cpu().numpy()
    rng = np.random.default_rng(seed)
    tree = cKDTree(cloud)
    pairs,seen = [],set()
    for i in rng.permutation(len(x)):
        ids = np.sort(tree.query_ball_point(cloud[i],1.25*max(SCALES)))
        dist = np.linalg.norm(cloud[ids]-cloud[i],axis=1)
        choices = [ids[np.abs(dist-s)<=.25*s] for s in SCALES]
        if not all(len(a) for a in choices):
            continue
        row = [(i,rng.choice(a)) for a in choices]
        keys = [tuple(sorted(pair)) for pair in row]
        if any(key in seen for key in keys):
            continue
        seen.update(keys)
        pairs.append(row)
        if len(pairs)==count:
            return torch.as_tensor(pairs,device=x.device).transpose(0,1)
    raise ValueError('Insufficient distinct neighbors at both scales.')


def summarize(name,x,basis,reference,pairs):
    d = basis.size(-1)
    ids,ab = pairs.unique(return_inverse=True)
    queries = x[ids]
    bases = {0:basis[ids]}
    confidence = {}
    for k in (16,64):
        bases[k],confidence[k] = frames(reference,queries,d,k)
    rows = []
    for s,ij in zip(SCALES,ab):
        w = queries[ij[:,1]]-queries[ij[:,0]]
        gap = {f'gap{k}':float(v[ij].amin(1).median()) for k,v in confidence.items()}
        truth = geometry(bases[0][ij],w)
        for k,q in bases.items():
            result = geometry(q[ij],w) if k else truth
            row = dict(name=name,d=d,scale=s,k=k,n=len(ij),dist=float(w.norm(dim=1).median()),
                       **gap,err=float((result['tail']-truth['tail']).abs().median()))
            for key,v in result.items():
                row[key] = float(v.median())
                row[key+'90'] = float(v.quantile(.9))
            rows.append(row)
    return rows


@torch.no_grad()
def surface(name,device):
    dataset,training,*_ = prepare(name,1)
    # The grid is independent of the 5,000 training observations used for PCA.
    points,basis = _mesh(name,128**2 if name=='circle' else 128)[:2]
    proj = torch.as_tensor(dataset.projection_matrix,dtype=torch.double)
    x = torch.from_numpy(points)@proj.T
    truth = torch.linalg.qr(proj@torch.from_numpy(basis),mode='reduced').Q
    reference = training.double()
    radius = (reference-reference.mean(0)).square().sum(1).mean().sqrt()
    pairs = local_pairs(x/radius)
    return summarize(name,(x/radius).to(device),truth.to(device),
                     (reference/radius).to(device),pairs.to(device))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--device',default='cuda')
    cfg = p.parse_args()
    torch.set_num_threads(1)
    folder = OUT/cfg.tag
    folder.mkdir(parents=True,exist_ok=False)
    data = []
    for name in SHAPES:
        print(name,flush=True)
        data.extend(surface(name,cfg.device))
    table(folder/'surface.csv',data)
