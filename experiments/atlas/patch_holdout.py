"""Refit from shortened clouds and test on a contiguous, never-seen training tail."""
import argparse
from pathlib import Path

import torch

from pilot import OUT,ROOT
from coverage_probe import pde
from path_probe import inspect
from path_fit import pool
from patch_train import initialize,fine_tune
from patch_model import Model,Backbone
from patch_eval import evaluate
from report import table


def run(cfg):
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    pde.RAW = cfg.source/'data/raw'
    raw = pde.load_data('lo')['diffusion_train']
    # Compare temporal thinning and prefix truncation at the same sample count.
    rows = []
    rng = torch.Generator().manual_seed(1)
    perm = torch.randperm(cfg.n,generator=rng)
    masks = [torch.arange(cfg.n),torch.linspace(0,len(raw)-1,cfg.n).long(),
             torch.randperm(len(raw),generator=torch.Generator().manual_seed(42))[:cfg.n]]
    for mode,ids in zip(('prefix','even','random'),masks):
        results = inspect(raw[ids[perm]])
        rows.append(dict(n=cfg.n,mode=mode,consensus=results[0]['consensus'],
                         accepted=results[0]['open_path'],branches=max(r['branches'] for r in results[1:])))
    table(folder/'density.csv',rows)
    train = raw[:cfg.n]
    center = train.mean(0)
    scale = (train-center).square().mean().sqrt()
    x,ids = pool((train-center)/scale,'expand',folder)
    if ids is None:
        raise ValueError('The shortened cloud did not pass the open-path screen.')
    x = x[ids].to(cfg.device)
    radius = (x-x.mean(0)).square().sum(1).mean().sqrt().item()
    q = x.mean(0)
    torch.manual_seed(1)
    axes = torch.pca_lowrank(x-q,q=64,center=False,niter=4)[2].double()
    features = ((x-q).double()@axes)/radius
    enc,moe,dec = initialize(features,True,1,4000,regular=True)
    fine_tune(enc,moe,dec,features,radius,1500,.8)
    # Only clean reconstructions. No Phase 1 checkpoint sees these holdouts.
    net = Model(Backbone(None,enc,dec,q.double(),axes,radius),moe).eval()
    rows = []
    for k in range(cfg.n,len(raw),512):
        test = ((raw[k:k+512]-center)/scale).to(cfg.device)
        r = evaluate(net,test,1.,'lo')
        print(cfg.n,k,r['hard'],r['owner_bad'],r['U_reversals'],flush=True)
        rows.append(dict(prefix=cfg.n,pool=len(x),first=k,**r))
    table(folder/'tail.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('n',type=int,choices=(2048,3072,3584))
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args())
