"""Training-only applicability of a single implicit constraint screen."""
import argparse
from pathlib import Path

import numpy as np
import torch

from pilot import OUT,ROOT,SHAPES,prepare
from data import pde
from implicit_fit import fit
from report import HERE,rows,table
from timeseries.data import GROUP
from timeseries.series import load_data


def inputs(name,source):
    if name in GROUP:
        ds = load_data(name,'cpu',root=source/'data/timeseries')
        idx = np.random.default_rng(1).choice(len(ds.train),8192,replace=False)
        return ds.from_ranks(ds.train,idx)
    if name=='fhn_stable':
        path = source/'data/raw/fhn_periodic.npy'
        return pde._read(path,(5632,2,128,128))[:4096]
    if name in ('lo','cylinder','ks'):
        pde.RAW = source/'data/raw'
        return pde.load_data(name)['diffusion_train']
    return prepare(name,1)[1]


def screen(x,d):
    width = x.size(1)
    x = x.double()
    x = x-x.mean(0)
    x = x/(x.norm()/len(x)**.5)
    # At rank 32 even a quadratic exceeds the fixed 512-term budget.
    if width>512:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(1)
            u,s,_ = torch.pca_lowrank(x,q=32,center=False,niter=4)
        x = u*s
    model,row = fit(x,d,damping=.02)
    return dict(width=width,truncated=int(width>512),selected=int(model is not None),**row)


def run(cfg):
    dims = {r['name']:int(r['d']) for r in rows(HERE/'results/applicability.csv')}
    dest = OUT/cfg.dest
    dest.mkdir(exist_ok=False,parents=True)
    for name in cfg.names or sorted(dims):
        x = inputs(name,cfg.source)
        row = screen(x,dims[name])
        result = [dict(name=name,noise=0.,**row)]
        if name in SHAPES:
            # Same training cloud. Noise is specified relative to the centered RMS.
            gen = torch.Generator().manual_seed(31)
            noise = torch.randn(x.shape,generator=gen)
            noise *= (x-x.mean(0)).norm()/noise.norm()
            for a in (1.e-4,.01):
                result.append(dict(name=name,noise=a,**screen(x+a*noise,dims[name])))
        table(dest/f'{name}.csv',result)
        print(name,row['rank'],row['degree'],row['selected'],flush=True)
        del x


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dest')
    p.add_argument('names',nargs='*')
    p.add_argument('--source',type=Path,default=ROOT)
    torch.set_num_threads(1)
    run(p.parse_args())
