"""Held-out reconstruction bounds for K polynomial charts of total degree p.

Hard routing and codes are unrestricted. The bounds need not hold for Soft
averages or arbitrary smooth decoders. Use q=1 for the identity feature map.
For q>1 use the qth tensor power of (a,x)/||(a,x)||. Its Lipschitz constant
is at most sqrt(q)/a because the normalized vector has unit length and its
differential is tangent to the sphere. Each chart's lifted predictions span
at most C(d+pq,d) columns: normalization only multiplies each row by a scalar.
"""
import argparse
from math import comb, sqrt
from pathlib import Path

import numpy as np
import torch

from pilot import OUT, ROOT, SYSTEMS, prepare
from report import rows, table
from topology import _mesh
import data.pde as pde
from pde.run import SYSTEMS as FIELDS
from timeseries.data import GROUP
from timeseries.series import load_data


def observations(name,source,device):
    """Use the same points and error units as cycle_transfer, without loading a model."""
    if name=='circle':
        ds,train,*_ = prepare(name,1)
        test = torch.from_numpy(_mesh(name,128**2)[0]@ds.projection_matrix.T).float()
        ref = (test-test.mean(0)).square().mean().sqrt().item()
        d = SYSTEMS[name][0]
    elif name in FIELDS:
        pde.RAW = source/'data/raw'
        data = pde.load_data(name)
        train = data['diffusion_train']
        test = data['test'].flatten(0,1)
        ref = data['evaluation_scale'].item()
        if name in ('lo','ks'):
            raw = data['train'].flatten(0,1)
            part = raw[torch.linspace(0,len(raw)-1,2048).long()].to(device)
            ref = (part-part.mean(0)).square().mean().sqrt().item()
        d = FIELDS[name][0]
    else:
        ds = load_data(name,device,root=source/'data/timeseries')
        def subset(split):
            ids = np.random.default_rng(20261213).choice(len(split),min(len(split),8192),replace=False)
            return ds.from_ranks(split,ids)
        train,test,ref = subset(ds.train),subset(ds.test),1.
        # Use only the recorded MLE configuration. Never estimate d on test points.
        config = rows(OUT.parent/'results/matched_series.csv')
        (k,d), = {(int(r['K']),int(r['d'])) for r in config if r['name']==name}
        if k!=2*d:
            raise ValueError('Expected K=2d')
    # In these coordinates a Euclidean norm is a per-frame RMSE or NRMSE.
    unit = ref*sqrt(test.shape[1])
    center = train.mean(0,dtype=torch.double)
    energy = sum(float((v.double()-center).square().sum()) for v in train.split(256))
    radius = sqrt(energy/len(train))/unit
    return (test.double()-center)/unit,radius,d


def tails(gram,width):
    """Squared singular-value tails by retained rank. Use float64 and suppress roundoff."""
    eig = torch.linalg.eigvalsh(gram).cpu().numpy()
    tol = 64*np.finfo(float).eps*max(width,len(eig))*eig[-1]
    if not np.isfinite(eig).all() or eig[0]<-tol:
        raise FloatingPointError('Invalid positive semidefinite Gram matrix')
    eig = np.maximum(eig-tol,0.)
    return np.r_[eig.cumsum()[::-1],0.]


def bounds(tail,n,rank,lip2,epsilon):
    """Replacing m bad rows by the true features raises rank by at most m."""
    if rank>=len(tail)-1:
        return 0.,0
    energy = tail[rank:]/lip2
    possible = energy<=(n-np.arange(len(energy)))*epsilon**2
    return float(energy[0]),int(np.flatnonzero(possible)[0])


@torch.no_grad()
def audit(x,radius,d,device,block=2048,epsilon=.05):
    n,width = x.shape
    if not n or d<1 or block<1 or not np.isfinite(radius) or radius<=0:
        raise ValueError('Invalid sample or training radius')
    k = 2*d
    blocks = (n+block-1)//block
    results = {}
    # Disjoint blocks all obey the same rank bound. Sum energies before dividing by n.
    for i in range(blocks):
        points = x[i::blocks].to(device=device,dtype=torch.double)
        m = len(points)
        gram = None
        for q in (1,2,3,4,6,8):
            cap = min(m,width if q==1 else comb(width+q,q))
            tail = None
            for p in (1,2,3,4,6):
                rank = k*comb(d+p*q,d)
                row = results.setdefault((p,q),dict(K=k,d=d,n=n,D=width,block=block,
                    blocks=blocks,radius=radius,epsilon=epsilon,p=p,q=q,R=rank,
                    informative=0,rmse_lower=0.,bad_lower=0))
                if rank>=cap:
                    continue
                if tail is None:
                    if q==1 and width<m:
                        tail = tails(points.T@points,width)
                    else:
                        if gram is None:
                            gram = points@points.T
                        if q==1:
                            tail = tails(gram,width)
                        else:
                            norm = (gram.diag()+radius**2).sqrt()
                            kernel = (gram+radius**2)/norm[:,None]/norm[None,:]
                            tail = tails(kernel.pow_(q),width)
                lip2 = 1. if q==1 else q/radius**2
                energy,bad = bounds(tail,m,rank,lip2,epsilon)
                row['informative'] = 1
                row['rmse_lower'] += energy
                row['bad_lower'] += bad
    for row in results.values():
        row['rmse_lower'] = sqrt(row['rmse_lower']/n)
        yield row


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('names',nargs='+',choices=('circle','lo','ks','cylinder',*GROUP))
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
        x,radius,d = observations(name,args.source,args.device)
        block = 4096 if d>=10 else 2048
        records = [dict(name=name,**r) for r in audit(x,radius,d,args.device,block)]
        table(dest,records)
