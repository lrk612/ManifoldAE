"""Training-only diagnostics for selecting local coordinates. No model or test scores."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import connected_components
import torch
from pilot import ROOT, OUT, SYSTEMS, prepare
from prior import graph, centers
from cover import stress
import data.pde as pde
from pde.run import SYSTEMS as FIELDS
from timeseries.data import GROUP
from timeseries.series import load_data
from timeseries.dimension import pooled_mle


def observations(name,source):
    if name in SYSTEMS:
        return prepare(name,1)[1].numpy(),SYSTEMS[name][0]
    if name in FIELDS:
        pde.RAW = source/'data/raw'
        train = pde.load_data(name)['diffusion_train']
        x = train-train.mean(0)
        torch.manual_seed(1)
        u,s,_ = torch.pca_lowrank(x/x.square().mean().sqrt(),q=32,center=False,niter=4)
        return (u*s).numpy(),FIELDS[name][0]
    ds = load_data(name,'cpu',root=source/'data/timeseries')
    ranks = np.random.default_rng(1).choice(len(ds.train),8192,replace=False)
    x = ds.from_ranks(ds.train,ranks).numpy()
    d = int(np.rint(pooled_mle(x).mean()))
    return x,d


def audit(x,d,name,k=40):
    rng = np.random.default_rng(1)
    adj,idx = graph(x,k)
    components = connected_components(adj,return_labels=False)
    sub = rng.choice(len(x),min(1024,len(x)),replace=False)
    patches = x[idx[sub]].astype('float64')
    sv = np.linalg.svd(patches-patches.mean(1,keepdims=True),compute_uv=False)
    good = sv[:,d-1]>1.e-8
    ratio = sv[good,d]/sv[good,d-1]
    common = dict(name=name,d=d,samples=len(x),graph_components=components,
                  local_rank_deficient=int((~good).sum()),patches=len(good),
                  ratio_median=float(np.median(ratio)) if len(ratio) else None,
                  ratio_p95=float(np.quantile(ratio,.95)) if len(ratio) else None)
    for count in [2*d,4*d,8*d]:
        row = dict(**common,K=count,min_cell=None,small_cells=None,
                   disconnected_or_invalid=None,median_stress=None,worst_stress=None,pass_limit=0)
        if components<=count:
            dist,c = centers(x,adj,count,1,False)
            nearest = dist.min(1)
            sizes = np.bincount(dist.argmin(1),minlength=count)
            row.update(min_cell=int(sizes.min()),small_cells=int((sizes<=d).sum()))
            scale = np.quantile(nearest,.9)
            if scale>1.e-10 and np.isfinite(scale):
                values = []
                for j,anchor in enumerate(c):
                    region = np.flatnonzero((dist[:,j]-nearest)<scale/3)
                    try:
                        values.append(stress(adj,region,anchor,d))
                    except (ValueError,np.linalg.LinAlgError):
                        values.append(np.inf)
                row.update(disconnected_or_invalid=int((~np.isfinite(values)).sum()),
                           median_stress=np.median(values),worst_stress=max(values),
                           pass_limit=int(max(values)<=.1))
        print(name,count,row['min_cell'],row['worst_stress'],row['pass_limit'],flush=True)
        yield row
        if row['pass_limit']:
            return


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='+',choices=[*SYSTEMS,*FIELDS,*GROUP])
    p.add_argument('--source',type=Path,default=ROOT)
    cfg=p.parse_args()
    torch.set_num_threads(1)
    folder = OUT/'applicability'
    folder.mkdir(exist_ok=True,parents=True)
    for name in cfg.names:
        x,d = observations(name,cfg.source)
        values = list(audit(x,d,name))
        with (folder/f'{name}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=values[0].keys())
            w.writeheader()
            w.writerows(values)
