"""Separate representation, overlap and routing failures on fixed held-out edges.

Latent inversion uses the target itself. It is a diagnostic, never a test score.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from learn import experts
from pilot import OUT, ROOT, load, prepare, smooth
from pde_transfer import encode, even, SpatialMoEBottleneckNet, SYSTEMS, pde
from real_check import GROUP, MoE_BottleneckNet, TemporalNet, load_data, heldout_edges
from report import table


def counts(err,logits,edges,tol=.05,margin=.5):
    """Each event is a subset of the previous one. Keep the same endpoints."""
    owner = logits.argmax(1)
    support = logits.amax(1,keepdim=True)-logits<margin
    dual = support.sum(1)>=2
    good = err<=tol
    valid = good.any(1)
    i,j = edges
    swap = owner[i]!=owner[j]
    a,b = i[swap],j[swap]
    match = good[a]&good[b]
    both = match.gather(1,torch.stack([owner[a],owner[b]],1)).all(1)
    chosen = err.gather(1,owner[:,None])
    return dict(points=len(err),any_ok=int(valid.sum()),two_ok=int((good.sum(1)>=2).sum()),
                dual=int(dual.sum()),dual_ok=int(((good|~support).all(1)&dual).sum()),
                owner_rms=float(chosen.square().mean().sqrt()),
                best_rms=float(err.amin(1).square().mean().sqrt()),
                switches=len(a),each=int((valid[a]&valid[b]).sum()),
                one_common=int(match.any(1).sum()),two_common=int((match.sum(1)>=2).sum()),
                actual_pair=int(both.sum()))


def invert(decode,z,x,steps):
    """Damped residual descent with a separate step length per (point, chart)."""
    def loss(code):
        return (decode(code)-x[:,None]).square().mean(-1)
    z = z.detach()
    rate = z.new_full(z.shape[:2],.5)
    initial = loss(z).detach()
    best = initial
    for _ in range(steps):
        z = z.detach().requires_grad_(True)
        grad, = torch.autograd.grad(loss(z).sum(),z)
        with torch.no_grad():
            step = rate*best/grad.square().sum(-1).clamp_min(1.e-20)
            trial = z-step[...,None]*grad
            update = loss(trial)
            keep = update<best
            best = torch.where(keep,update,best)
            z = torch.where(keep[...,None],trial,z)
            rate = torch.where(keep,(rate*1.25).clamp_max(1.),rate*.25)
    return initial.sqrt(),best.sqrt()


def inspect(net,x,scale,steps):
    net.eval().requires_grad_(False)
    def decode(z):
        h = torch.stack([exp.decoder(z[:,k]) for k,exp in enumerate(net.moe.experts)],1)
        return net.autoencoder.decode(h.flatten(0,1)).unflatten(0,z.shape[:2])
    logits,errs,opt = [],[],[]
    for block in x.split(32 if x.shape[1]>1024 else 256):
        h = encode(net.autoencoder,block)
        _,z = experts(net.moe,h)
        logits.append(net.moe.gate(h))
        before,after = invert(decode,z,block,steps)
        errs.append(before*scale)
        opt.append(after*scale)
    return tuple(map(torch.cat,(logits,errs,opt)))


def checkpoint(path):
    return torch.load(path,map_location='cpu',weights_only=True)


def fields(name,cfg,tags=('v7','uniform','aligned')):
    pde.RAW = cfg.source/'data/raw'
    data = pde.load_data(name)
    d = SYSTEMS[name][0]
    width = data['diffusion_train'].shape[-1]
    root = cfg.source/'log'/name/f'x{width}_z64/seed1'
    stats = checkpoint(root/'normalization.pth')
    seq = (data['test']-stats['center'])/stats['scale']
    ref = data['evaluation_scale']
    if name in ('lo','ks'):
        train = even(data['train'].flatten(0,1),2048).to(cfg.device)
        ref = (train-train.mean(0)).square().mean().sqrt()
    models = {}
    for tag in tags:
        if name=='ks':
            net = MoE_BottleneckNet(width,64,intrinsic_dim=d,n_experts=2*d)
        else:
            net = SpatialMoEBottleneckNet(data['field_shape'],64,d,2*d)
        if tag=='v7':
            state = checkpoint(root/f'K{2*d}D{d}/MoE/model.pth')
        else:
            ck = checkpoint(OUT/'pde_transfer'/tag/f'{name}_refined.pth')
            smooth(net.autoencoder,ck['args']['beta'])
            smooth(net.moe,ck['args']['local_beta'])
            state = ck['model']
        net.load_state_dict(state)
        models[tag] = net
    return seq.to(cfg.device),stats['scale'].item()/ref.item(),models


def series(name,cfg):
    folder = OUT/'real_refine/keep'/name
    ds = load_data(name,cfg.device,root=cfg.source/'data/timeseries')
    n = len(ds.test)
    ranks = np.random.default_rng(20261213).choice(n,min(n,8192),replace=False)
    x = ds.from_ranks(ds.test,ranks)
    root = cfg.source/'log/timeseries'/GROUP[name]/name/f'x{ds.width}_z64/seed1'
    ck = checkpoint(folder/'refined.pth')
    d = ck['args']['d']
    models = {}
    for tag in ('v7','refined'):
        net = MoE_BottleneckNet(ds.width,intrinsic_dim=d,n_experts=2*d)
        if GROUP[name]=='cnn':
            net.autoencoder = TemporalNet(ds.C)
        state = checkpoint(root/f'K{2*d}D{d}/MoE/model.pth') if tag=='v7' else ck['model']
        net.load_state_dict(state)
        models[tag] = net
    return x,1.,models


def run(name,cfg):
    if name=='lorenz':
        from flow_test import heldout
        ds,train,*_ = prepare(name,1)
        x = heldout(ds).to(cfg.device)
        scale = 1/(train-train.mean(0)).square().mean().sqrt().item()
        models = {k:load(name,k,'cpu') for k in ('base','flow_ft','flow8R')}
    elif name in SYSTEMS:
        x,scale,models = fields(name,cfg)
    else:
        x,scale,models = series(name,cfg)
    if x.ndim==3:
        ids = torch.arange(x.shape[0]*x.shape[1],device=x.device).reshape(x.shape[:2])
        edges = ids[:,:-1].flatten(),ids[:,1:].flatten()
        x = x.flatten(0,1)
    else:
        edges = heldout_edges(x,40)
    rows = []
    for tag,net in models.items():
        logits,raw,opt = inspect(net.to(cfg.device),x,scale,cfg.steps)
        for steps,error in ((0,raw),(cfg.steps,opt)):
            row = dict(name=name,model=tag,steps=steps,**counts(error,logits,edges))
            print(row,flush=True)
            rows.append(row)
    folder = OUT/'coverage'
    folder.mkdir(exist_ok=True)
    table(folder/f'{name}.csv',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='+',choices=[*SYSTEMS,*GROUP,'lorenz'])
    p.add_argument('--device',default='cuda')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--steps',type=int,default=20)
    args=p.parse_args()
    torch.set_num_threads(1)
    for name in args.names:
        run(name,args)
