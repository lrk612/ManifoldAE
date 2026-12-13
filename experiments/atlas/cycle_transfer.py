"""Evaluate the fixed re-encoding score across charts, native fields and time series."""
import argparse
from pathlib import Path

import numpy as np
import torch

from pilot import OUT, ROOT, SHAPES, prepare
from cycle_gate import CleanGate
from graph_limit import cases, trajectory, limits
from coverage_probe import fields, checkpoint, pde, counts
from real_check import GROUP, load_data, TemporalNet, MoE_BottleneckNet, heldout_edges
from pde_transfer import SYSTEMS
from verify import encode
from report import table


def data(name,cfg):
    if name in SHAPES:
        x,edges,scale,models = cases(name,cfg)
        train = prepare(name,1)[1]
        return train,x,edges,scale,models['matched12']
    if name in SYSTEMS:
        tracks,scale,models = fields(name,cfg,('matched',))
        x,edges = trajectory(tracks)
        raw = pde.load_data(name)['diffusion_train']
        stats = checkpoint(cfg.source/'log'/name/f'x{raw.shape[1]}_z64/seed1/normalization.pth')
        train = (raw-stats['center'])/stats['scale']
        return train,x,edges,scale,models['matched']
    ds = load_data(name,cfg.device,root=cfg.source/'data/timeseries')
    def subset(split):
        idx = np.random.default_rng(20261213).choice(len(split),min(len(split),8192),replace=False)
        return ds.from_ranks(split,idx)
    x = subset(ds.test)
    ck = checkpoint(OUT/'real_refine/matched'/name/'refined.pth')
    d = ck['args']['d']
    net = MoE_BottleneckNet(ds.width,intrinsic_dim=d,n_experts=2*d)
    if GROUP[name]=='cnn':
        net.autoencoder = TemporalNet(ds.C)
    net.load_state_dict(ck['model'])
    return subset(ds.train),x,heldout_edges(x,40),1.,net


@torch.no_grad()
def run(name,cfg):
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=True,parents=True)
    dest = folder/f'{name}.csv'
    if dest.exists():
        raise FileExistsError(dest)
    train,x,edges,scale,net = data(name,cfg)
    net = net.to(cfg.device).eval()
    edges = tuple(i.cpu() for i in edges)
    size = 32 if x.shape[1]>1024 else 256
    h = torch.cat([encode(net,v.to(cfg.device)) for v in train.split(size)])
    radius = (h-h.mean(0)).square().sum(1).mean().sqrt()
    if not radius.isfinite() or radius<=0:
        raise ValueError('Invalid training feature radius.')
    gates = {'gate':net.moe.gate,'bounded':CleanGate(net,radius,'bounded')}
    logits,soft = ({k:[] for k in gates} for _ in range(2))
    errors = []
    for block in x.split(size):
        pts = block.to(cfg.device)
        h = encode(net,pts)
        f = torch.stack([expert(h)[0] for expert in net.moe.experts],1)
        y = net.autoencoder.decode(f.flatten(0,1)).unflatten(0,f.shape[:2])
        errors.append((y-pts[:,None]).square().mean(2).sqrt().cpu()*scale)
        for key,gate in gates.items():
            score = gate(h)
            avg = (score.softmax(1)[...,None]*y).sum(1)
            logits[key].append(score.cpu())
            soft[key].append((avg-pts).square().mean(1).cpu())
    err = torch.cat(errors)
    rows = []
    for key in gates:
        score = torch.cat(logits[key])
        owner = score.argmax(1)
        stats = counts(err,score,edges)
        stats.update(limits(err,owner,edges))
        rows.append(dict(name=name,tag=key,K=net.moe.n_experts,active=len(owner.unique()),
                         radius=float(radius),soft=float(torch.cat(soft[key]).mean().sqrt()*scale),**stats))
    table(dest,rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('names',nargs='+',choices=[*SHAPES,*SYSTEMS,*GROUP])
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    p.set_defaults(extension=False)
    torch.set_num_threads(1)
    args = p.parse_args()
    for name in args.names:
        run(name,args)
