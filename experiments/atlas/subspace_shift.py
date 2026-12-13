"""Compare train-fitted affine PCA with split-wise PCA as a drift diagnostic.

The latter uses held-out data only to measure within-split spread. Both use
the training error scale of cycle_transfer. All subspaces are approximate.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from pilot import ROOT, OUT
from report import rows, table
import data.pde as pde
from pde.run import SYSTEMS
from timeseries.data import GROUP
from timeseries.series import load_data

SEED = 20261213


def observations(name,source,device):
    if name in GROUP:
        ds = load_data(name,device,root=source/'data/timeseries')
        def subset(split):
            idx = np.random.default_rng(SEED).choice(len(split),min(len(split),8192),replace=False)
            return ds.from_ranks(split,idx)
        config = rows(OUT.parent/'results/matched_series.csv')
        d, = {int(r['d']) for r in config if r['name']==name}
        return {k:subset(getattr(ds,k)) for k in ('train','val','test')},d,1.

    pde.RAW = source/'data/raw'
    data = pde.load_data(name)
    parts = dict(train=data['diffusion_train'],primary=data['train'].flatten(0,1),
                 val=data['val'].flatten(0,1),test=data['test'].flatten(0,1))
    ref = data['evaluation_scale'].item()
    if name in ('ks','lo'):
        x = parts['primary']
        z = x[torch.linspace(0,len(x)-1,2048).long()].to(device)
        ref = (z-z.mean(0)).square().mean().sqrt().item()
    return parts,SYSTEMS[name][0],ref


def fit(x,rank,device):
    # Oversample the retained axes without forming a D by D covariance.
    torch.manual_seed(SEED)
    x = x.to(device)
    center = x.mean(0)
    q = min(rank+16,*x.shape)
    _,_,v = torch.pca_lowrank(x-center,q=q,center=False,niter=5)
    return center,v[:,:rank].contiguous()


def errors(x,model,ranks,ref):
    # Form residuals explicitly to avoid subtracting nearly equal energies.
    center,v = model
    totals = v.new_zeros(len(ranks),dtype=torch.double)
    for chunk in x.split(128):
        z = chunk.to(v.device)-center
        code = z@v
        for i,r in enumerate(ranks):
            if r<z.shape[1]:
                delta = z-code[:,:r]@v[:,:r].T
                totals[i] += delta.square().sum(dtype=torch.double)
    return ((totals/x.numel()).sqrt()/ref).tolist()


@torch.no_grad()
def audit(parts,d,ref,device):
    train = parts['train']
    width = train.shape[1]
    ranks = sorted({min(r,width) for r in (d+1,2*d+1,8*d)})
    model = fit(train,max(ranks),device)
    tail_n = 0
    if 'primary' in parts:
        # Auxiliary simulation frames need not be on the main trajectory.
        tail_n = max(1,len(parts['primary'])//10)
        tail = fit(parts['primary'][-tail_n:],max(ranks),device)
    for split,x in parts.items():
        own = model if split=='train' else fit(x,max(ranks),device)
        transferred = errors(x,model,ranks,ref)
        oracle = transferred if split=='train' else errors(x,own,ranks,ref)
        shift = errors(own[0][None,:],model,ranks,ref)
        late = errors(x,tail,ranks,ref) if tail_n else [None]*len(ranks)
        for i,r in enumerate(ranks):
            yield dict(d=d,D=width,n=len(x),split=split,rank=r,fit_n=len(train),tail_n=tail_n,
                       train_rmse=transferred[i],self_rmse=oracle[i],mean_shift=shift[i],
                       tail_rmse=late[i])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('names',nargs='+',choices=('ks','lo','cylinder',*GROUP))
    parser.add_argument('--source',type=Path,default=ROOT)
    parser.add_argument('--device',default='cuda')
    args = parser.parse_args()
    if not args.tag or Path(args.tag).name!=args.tag or args.tag=='..':
        parser.error('Use a single output folder name')
    torch.set_num_threads(1)
    folder = OUT/args.tag
    folder.mkdir(parents=True,exist_ok=True)
    for name in args.names:
        dest = folder/f'{name}.csv'
        if dest.exists():
            raise FileExistsError(dest)
        stats = audit(*observations(name,args.source,args.device),args.device)
        table(dest,[dict(name=name,**r) for r in stats])
