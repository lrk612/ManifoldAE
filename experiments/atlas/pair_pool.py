"""Unordered training cloud and graph targets shared by the paired coordinate losses."""
from types import SimpleNamespace

import numpy as np
from scipy.sparse.csgraph import connected_components,dijkstra
import torch

from pilot import SYSTEMS,prepare
from core.model import BottleneckNet
from coverage_probe import checkpoint,pde
from pde.conv_backbone import SpatialBottleneckNet
from prior import farthest,graph,prior


COUNTS = dict(circle=2,sphere=4,lo=2,cylinder=2)


def inputs(cfg):
    name = cfg.name
    if name in SYSTEMS:
        ds,x,truth,ts,_ = prepare(name,1)
        root = cfg.source/'log'/name/'x64_z64/seed1'
        net = BottleneckNet(64)
        info = dict(ds=ds,truth=truth,ts=ts)
        d = SYSTEMS[name][0]
    else:
        pde.RAW = cfg.source/'data/raw'
        info = pde.load_data(name)
        a = info['diffusion_train']
        root = cfg.source/'log'/name/f'x{a.shape[1]}_z64/seed1'
        stats = checkpoint(root/'normalization.pth')
        info['stats'] = stats
        x = (a-stats['center'])/stats['scale']
        net = SpatialBottleneckNet(info['field_shape'])
        d = 1
    net.load_state_dict(checkpoint(root/'model.pth'))
    return net.to(cfg.device).eval().requires_grad_(False),x.to(cfg.device),info,d


def whitening(x,ridge=.05):
    a = x.double()-x.double().mean(0)
    s,v = torch.linalg.eigh(a.T@a/len(x))
    return (v/(s.clamp_min(0)+ridge**2*s.max()).sqrt()).to(x)


def neighbors(a,d):
    """Use a small connected graph without relying on the input order."""
    k = min(3 if d==1 else 40,len(a)-1)
    while True:
        adj,_ = graph(a,k)
        if connected_components(adj,return_labels=False)==1:
            return k,adj
        if k>=min(192,len(a)-1):
            raise ValueError('Disconnected training cloud.')
        k = min(2*k,192,len(a)-1)


def medoids(adj,K,seed):
    """Approximate intrinsic medoids so a folded cell cannot jump to a nearby turn."""
    n = adj.shape[0]
    rng = np.random.default_rng(seed)
    gen = farthest(lambda i:dijkstra(adj,indices=i),n,int(rng.integers(n)))
    dist = np.stack([next(gen) for _ in range(K)],1)
    for _ in range(5):
        winner = dist.argmin(1)
        anchors = []
        for k in range(K):
            ids = np.flatnonzero(winner==k)
            points = rng.choice(ids,min(32,len(ids)),replace=False)
            cost = dijkstra(adj,indices=points)[:,ids].sum(0)
            anchors.append(ids[cost.argmin()])
        dist = dijkstra(adj,indices=anchors).T
    return anchors


@torch.no_grad()
def pool(cfg):
    early,raw,info,d = inputs(cfg)
    K = COUNTS[cfg.name]
    order = torch.randperm(len(raw),generator=torch.Generator().manual_seed(1)).to(raw.device)
    x = raw[order]
    mean = x.mean(0)
    radius = (x-mean).square().sum(1).mean().sqrt()
    torch.manual_seed(1)
    axes = (torch.eye(64,device=x.device) if x.size(1)==64 else
            torch.pca_lowrank(x-mean,q=64,center=False,niter=4)[2])
    a = ((x-mean)@axes)/radius
    h = torch.cat([early.encode(.99*b,b.new_full((len(b),1),.99)) for b in x.split(64)])
    axes0 = whitening(a)
    white = a@axes0
    graph_input = white.cpu().double().numpy()
    degree,adj = neighbors(graph_input,d)
    anchors = medoids(adj,K,cfg.seed)
    nbr,score,weight,ref,valid = prior(graph_input,d,K,degree,cfg.seed,anchors=anchors)
    if not np.isfinite(score).all() or not (valid[weight>0]>0).all():
        raise ValueError('Missing local reference direction.')
    tensors = [torch.tensor(v,device=a.device,dtype=a.dtype) for v in (score,weight,ref)]
    return SimpleNamespace(early=early,raw=raw,info=info,d=d,K=K,order=order,mean=mean,
                           radius=radius,axes=axes,a=a,h=h,axes0=axes0,degree=degree,anchors=anchors,
                           nbr=torch.as_tensor(nbr,device=a.device),scores=tensors[0],
                           weight=tensors[1],ref=tensors[2])
