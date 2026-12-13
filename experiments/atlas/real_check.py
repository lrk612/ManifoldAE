"""Transfer graph-guided charts to the 11 retained time series. No manifold labels.

Use --source /path/to/repo for data/timeseries and log/timeseries. Each model
uses the same held-out ranks. Reconstruction is a subset estimate, while W1
keeps the full official generation protocol. Local graph edges are diagnostics
of finite samples, not temporal transitions or a smoothness certificate.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
import torch

from pilot import ROOT, OUT, MoE_BottleneckNet, smooth, save_state
from prior import graph, centers
from learn import experts
from pde_transfer import encode, fit
from pde.evaluate import SAMPLES, generation_distance, sample
from timeseries.data import GROUP
from timeseries.dimension import geometry
from timeseries.series import load_data
from timeseries.temporal import TemporalNet


def targets(x, d, cfg):
    """Same graph target and support as prior(). Skip MDS for zero alignment."""
    points = x.cpu().numpy()
    k = 2*d
    adj,nbr = graph(points,cfg.nn)
    components = connected_components(adj,return_labels=False)
    if components>k:
        raise ValueError(f'{components} components, only {k} charts available')
    dist,_ = centers(points,adj,k,cfg.seed,False)
    best = dist.min(1)
    scale = np.quantile(best,.90)
    if scale<=1e-10 or not np.isfinite(scale):
        raise ValueError('Invalid 90th percentile graph radius')
    gap = (dist-best[:,None])/scale
    count = np.bincount(dist.argmin(1),minlength=k)
    print('CELLS',count,'components',components,flush=True)
    if count.min()<=d:
        print('WARNING',int((count<=d).sum()),'training cells contain at most d points',flush=True)
    return nbr,-12*gap,np.clip(2-6*gap,0,1),np.zeros((len(x),k,d)),np.zeros_like(gap)


def heldout_edges(x, nn):
    # Exclude equal observations even when their time and node indices differ.
    adj,_ = graph(x.cpu().numpy(),nn)
    i,j = adj.nonzero()
    i,j = i[i<j],j[i<j]
    keep = adj[i,j].A1>1e-10
    return tuple(torch.as_tensor(v[keep],device=x.device,dtype=torch.long) for v in (i,j))


def local_metrics(x, logits, residual, edges, margin=.5, tolerance=.05):
    """Check nonzero undirected kNN edges and all experts covering both endpoints."""
    i,j = edges
    owner = logits.argmax(1)
    support = logits.amax(1,keepdim=True)-logits<margin
    rmse = residual.square().mean(-1).sqrt()
    dual = support.sum(1)>=2
    both = ((rmse<=tolerance)|~support).all(1)
    swaps = owner[i]!=owner[j]
    a,b = i[swaps],j[swaps]
    worst = torch.stack([rmse[a,owner[a]],rmse[a,owner[b]],
                         rmse[b,owner[a]],rmse[b,owner[b]]]).amax(0)
    ratios = []
    covered = torch.zeros_like(i,dtype=torch.bool)
    for k in range(logits.shape[1]):
        inside = support[i,k]&support[j,k]
        covered |= inside
        for r in torch.where(inside)[0].split(8192):
            if len(r):
                u,v = i[r],j[r]
                delta = (x[u]-x[v]).norm(dim=1)
                ratios.append((residual[u,k]-residual[v,k]).norm(dim=1)/delta)
    rho = torch.cat(ratios) if ratios else None
    flags = []
    active = owner.unique().numel()
    if active==1:
        flags.append('single_owner')
    if not dual.any():
        flags.append('no_dual_points')
    elif not both[dual].all():
        flags.append('dual_above_5pct')
    if not len(worst):
        flags.append('no_switch_edges')
    if rho is None:
        flags.append('no_secants')
    elif not torch.isfinite(rho).all() or rho.max()>=1:
        flags.append('secant_bound_failed')
    return dict(active=active,edges=len(i),covered_edges=int(covered.sum()),
                secants=0 if rho is None else len(rho),
                rho_p95=None if rho is None else float(rho.quantile(.95)),
                rho_max=None if rho is None else float(rho.max()),
                dual_points=int(dual.sum()),dual_ok=int((dual&both).sum()),
                switch_edges=len(worst),switch_ok=int((worst<=tolerance).sum()),
                switch_error_p95=float(worst.quantile(.95)) if len(worst) else None,
                warnings='|'.join(flags))


@torch.no_grad()
def evaluate(label, net, x, channels, edges, ts, truth=None, noise=None):
    """RMSE after train-only standardization. Most recent values are first."""
    global_only = label=='phase1'
    modes = [('global',None)] if global_only else [('soft',False),('hard',True)]
    base = net if global_only else net.autoencoder
    differences, scores = [],[]
    full = torch.zeros((len(modes),x.shape[1]),device=x.device,dtype=torch.float64)
    for block in x.split(128):
        h = encode(base,block)
        if global_only:
            outputs = [base.decode(h)]
        else:
            logits = net.moe.gate(h)
            f,_ = experts(net.moe,h)
            y = base.decode(f.flatten(0,1)).unflatten(0,logits.shape)
            hard = y[torch.arange(len(h),device=x.device),logits.argmax(1)]
            outputs = [base.decode((f*logits.softmax(1)[...,None]).sum(1)),hard]
            differences.append(y-block[:,None])
            scores.append(logits)
        full += (torch.stack(outputs)-block).square().sum(1,dtype=torch.float64)
    if not torch.isfinite(full).all():
        raise FloatingPointError('Nonfinite test reconstruction')
    row = dict(model=label,n_test=len(x))
    for idx,(key,hard) in enumerate(modes):
        row[key+'_full'] = float((full[idx].mean()/len(x)).sqrt())
        row[key+'_end'] = float((full[idx,:channels].mean()/len(x)).sqrt())
        if truth is not None:
            generated,_ = sample(net,noise,None if global_only else ts, bool(hard))
            row[key+'_w1'] = generation_distance(truth,generated)
    if not global_only:
        row.update(local_metrics(x,torch.cat(scores),torch.cat(differences),edges))
    print('TEST',row,flush=True)
    return row


def run(name,cfg):
    folder = OUT/'real_check'/cfg.tag/name
    folder.mkdir(exist_ok=True,parents=True)
    ds = load_data(name,cfg.device,root=cfg.source/'data/timeseries')
    # geometry uses exactly the seed-1, no-replacement 8,192 MLE training ranks.
    # Its spectral time is calculated on the entire training split, as in v7.
    d,ts,_,_,train = geometry(ds,folder)
    x = train.to(cfg.device)
    print('TRAIN',name,train.shape,'d',d,'ts',ts,flush=True)
    src = cfg.source/'log/timeseries'/GROUP[name]/name/f'x{ds.width}_z64/seed1'

    def model():
        net = MoE_BottleneckNet(ds.width,intrinsic_dim=d,n_experts=2*d)
        if GROUP[name]=='cnn':
            net.autoencoder = TemporalNet(ds.C)
        return net.to(cfg.device).eval()

    def load(path):
        return torch.load(path,map_location='cpu',weights_only=True)

    previous = model()
    previous.load_state_dict(load(src/f'K{2*d}D{d}/MoE/model.pth'))
    backbone = load(src/'model.pth')
    if any(not torch.equal(v.cpu(),backbone[k]) for k,v in previous.autoencoder.state_dict().items()):
        raise ValueError('Phase 1 weights differ from saved MoE')
    teacher = previous.autoencoder.requires_grad_(False)
    torch.manual_seed(cfg.seed)
    candidate = model()
    candidate.autoencoder.load_state_dict(backbone)
    smooth(candidate.autoencoder,cfg.beta)
    smooth(candidate.moe,cfg.local_beta)
    path = folder/'geo.pth'
    settings = {k:v for k,v in vars(cfg).items()
                if k not in ('tag','names','source','device','test_size','skip_generation')}
    settings.update(name=name,d=d,ts=ts)
    if path.is_file():
        saved = load(path)
        if saved['args']!=settings:
            raise ValueError('Training settings differ. Use another tag.')
        candidate.load_state_dict(saved['model'])
    else:
        guide = targets(x,d,cfg)
        fit(candidate,x,ts,guide,cfg,teacher=teacher)
        save_state(path,dict(model=candidate.state_dict(),args=settings))

    # Test observations first enter here. Every model uses exactly the same points.
    n = len(ds.test)
    ranks = np.random.default_rng(20261213).choice(n,min(n,cfg.test_size),replace=False)
    test = ds.from_ranks(ds.test,ranks)
    edges = heldout_edges(test,cfg.nn)
    truth = noise = None
    if not cfg.skip_generation:
        precision = torch.float64 if n>2**24 else torch.float32
        ids = torch.linspace(0,n-1,SAMPLES,device=cfg.device,dtype=precision).long()
        truth = ds.from_ranks(ds.test,ids.cpu().numpy())
        noise = torch.randn(truth.shape,generator=torch.Generator().manual_seed(20261129)).to(cfg.device)
    models = [('phase1',teacher),('v7',previous),('geo',candidate)]
    rows = [dict(name=name,group=GROUP[name],K=2*d,d=d,n_train=len(x),
                 **evaluate(label,net,test,ds.C,edges,ts,truth,noise)) for label,net in models]
    filename = 'reconstruction.csv' if cfg.skip_generation else 'scores.csv'
    with (folder/filename).open('w',newline='') as stream:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('names',nargs='+',choices=GROUP)
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    p.add_argument('--steps',type=int,default=6000)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--nn',type=int,default=40)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--skip-generation',action='store_true')
    p.add_argument('--test-size',type=int,default=8192)
    p.set_defaults(align=0.,beta=18.,local_beta=6.,route=.02,secant=.01,denoise=.2,feature=.1)
    args = p.parse_args()
    torch.set_num_threads(2)
    for system in args.names:
        run(system,args)
