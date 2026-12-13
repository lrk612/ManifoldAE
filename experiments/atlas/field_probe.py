"""Temporal shift and local PCA checks on the training and evaluation splits."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from pilot import OUT
import data.pde as pde
from pde.run import SYSTEMS


@torch.no_grad()
def inspect(name,root):
    pde.RAW = root/'data/raw'
    data = pde.load_data(name)
    train = data['diffusion_train'].cuda()
    d = SYSTEMS[name][0]
    center = train.mean(0)
    norm = (train-center).square().sum(1).mean().sqrt()
    train = (train-center)/norm
    torch.manual_seed(1)
    _,s,basis = torch.pca_lowrank(train,q=32,center=False,niter=3)
    f = train@basis
    rows = []
    print(name,'variance',float(s.square().sum()/train.square().sum()))
    for part in ['diffusion_train','val','test']:
        query = train if part=='diffusion_train' else (data[part][0].cuda()-center)/norm
        u = query@basis
        ds = torch.cdist(u,f)
        if part=='diffusion_train':
            ds.fill_diagonal_(float('inf'))
        near,j = ds.topk(40,largest=False)
        nn = (train[j[:,0]]-query).norm(dim=1)
        patch = f[j]
        pc = patch-patch.mean(1,keepdim=True)
        _,sing,vh = torch.linalg.svd(pc,full_matrices=False)
        ratio = sing[:,d]/sing[:,d-1].clamp_min(1e-7)
        diff = u-patch.mean(1)
        projection = torch.einsum('bkd,bd->bk',vh,diff)
        perp = projection[:,d:].norm(dim=1)
        row = dict(name=name,part=part,points=len(u),
                   nearest=float(nn.square().mean().sqrt()),nearest_p95=float(nn.quantile(.95)),
                   local_ratio=float(ratio.median()),off_tangent=float(perp.square().mean().sqrt()),
                   off_subspace=float((query-u@basis.T).square().sum(1).mean().sqrt()))
        print(row,flush=True)
        rows.append(row)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    rows=[]
    for name in SYSTEMS:
        rows.extend(inspect(name,args.source))
    with (OUT/'field_probe.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
