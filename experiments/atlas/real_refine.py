"""Train-only refinement of saved time-series experts, with no chart labels.

The encoder and decoder stay frozen. Each step uses B fresh windows and
B/2 graph edges from the MLE subsample. Optional v7 continuation uses the
original batch of 256 and 72 updates per epoch. With B=128 and 2,880 updates,
40 epochs match the count of clean windows, not the number of evaluations.
"""
import argparse
import copy
import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from real_check import (GROUP, ROOT, OUT, SAMPLES, MoE_BottleneckNet, TemporalNet,
                        load_data, geometry, experts, heldout_edges, evaluate,
                        encode, save_state)
from timeseries.train import fit as continue_v7
from optimization import optimize


@torch.no_grad()
def neighborhoods(model, x, nn):
    """Use only real neighbors. Give distant or incompatible branches zero weight."""
    i,j = heldout_edges(x,nn)
    if not len(i):
        raise ValueError('No distinct observations in training graph')
    base = model.autoencoder
    h = torch.cat([encode(base,b) for b in x.split(256)])
    logits = model.moe.gate(h)
    owner = logits.argmax(1)
    rmse = []
    for block,pts in zip(h.split(128),x.split(128)):
        f,_ = experts(model.moe,block)
        y = base.decode(f.flatten(0,1)).unflatten(0,f.shape[:2])
        rmse.append((y-pts[:,None]).square().mean(-1).sqrt())
    err = torch.cat(rmse)
    a,b = torch.cat((i,j)),torch.cat((j,i))
    own,other = owner[a],owner[b]
    gap = logits[a,own]-logits[a,other]
    # The other chart must be plausible at this endpoint. Stop supervision
    # beyond four logit units or above twice the owner's RMSE plus .05.
    penalty = ((err[a,other]-err[a,own])/(err[a,own]+.05)).clamp(0,1)
    w = (1-gap/4).clamp(0,1)*(1-penalty)*(own!=other)
    w = w.view(2,-1)
    seam = torch.where(w.amin(0)>0)[0]
    print('GRAPH',len(i),'edges',int((owner[i]!=owner[j]).sum()),'switches',
          len(seam),'supported on both sides',flush=True)
    return h,logits,owner,i,j,w,seam


def training_draws(ds, steps, batch, seed):
    """Reshuffle only training ranks, without materializing the full split."""
    rng = np.random.default_rng(seed)
    draws = torch.empty((steps*batch,ds.width),device=ds.device)
    for start in range(0,len(draws),len(ds.train)):
        count = min(len(ds.train),len(draws)-start)
        ranks = rng.choice(len(ds.train),count,replace=False)
        for first in range(0,count,8192):
            block = ds.from_ranks(ds.train,ranks[first:first+8192])
            draws[start+first:start+first+len(block)] = block
    return draws.view(steps,batch,-1)


def fit(model, teacher, x, draws, ts, cfg):
    device = x.device
    base,moe = model.autoencoder,model.moe
    base.requires_grad_(False)
    moe.requires_grad_(True)
    teacher.requires_grad_(False)
    hidden,logits,owner,left,right,trust,seam = neighborhoods(teacher,x,cfg.nn)
    b = cfg.batch
    row = torch.arange(b,device=device)
    ids = torch.arange(2*b,device=device)
    # Half the edges come from observed, mutually supported switches if present.
    n = b//4 if len(seam) else 0
    rates = [.0003,.00005]
    params = [{'params':m.parameters(),'lr':x.new_tensor(lr)}
              for m,lr in zip([moe.experts,moe.gate],rates)]
    opt = torch.optim.Adam(params,fused=True,capturable=x.is_cuda)
    cursor = torch.zeros(1,dtype=torch.long,device=device)
    scale = x.square().mean().clamp_min(1e-6)

    def step():
        opt.zero_grad(set_to_none=True)
        fresh = draws.index_select(0,cursor)[0]
        cursor.add_(1).remainder_(cfg.steps)
        edge = torch.randint(len(left),(b//2-n,),device=device)
        if n:
            edge = torch.cat((edge,seam[torch.randint(len(seam),(n,),device=device)]))
        i,j = left[edge],right[edge]
        ends = torch.cat((i,j))
        other = owner[ends].roll(b//2)
        w = trust[:,edge].flatten()
        pts = torch.cat((fresh,x[ends]))
        t = (ts+(1-ts)*torch.rand((b,1),device=device)).clamp(.01,.99)
        noisy = t*fresh+(1-t)*torch.randn_like(fresh)
        hf,hn = encode(base,fresh),base.encode(noisy,t)
        h = torch.cat((hf,hidden[ends],hn))
        original = torch.cat((teacher.moe.gate(hf),logits[ends],teacher.moe.gate(hn)))
        score = moe.gate(h)
        p = score.softmax(1)
        route = F.kl_div((score/2).log_softmax(1),(original/2).softmax(1),
                         reduction='batchmean')*4
        features,_ = experts(moe,h)
        # Reuse the decoded branches for clean reconstruction and late-time distillation.
        decoded = base.decode(features.flatten(0,1)).unflatten(0,p.shape)
        soft = (decoded*p[...,None]).sum(1)
        y = decoded[ids,score[:2*b].argmax(1)]
        alt = decoded[b+row,other]
        clean = .5*((y-pts).square().mean()+(soft[:2*b]-pts).square().mean())/scale
        # The own/adjacent pairing is defined by the unmodified gate, even if
        # the trained gate moves across this boundary.
        own = decoded[b+row,owner[ends]]
        primary_error = own-x[ends]
        alt_error = alt-x[ends]
        overlap = (w*alt_error.square().mean(1)).mean()/scale
        delta = (x[i]-x[j]).square().mean(1).clamp_min(1e-5*scale).repeat(2)
        common = torch.where(owner[ends]==other,1.,w)
        secant = (common*(alt_error-primary_error.roll(b//2,0)).square().mean(1)/delta).mean()

        # Preserve the original late-time velocity for both the soft mixture and
        # the teacher-selected branch. Early-time inference is unchanged.
        old,_ = experts(teacher.moe,hn)
        g = original[-b:].softmax(1)
        selected = g.argmax(1)
        old_y = base.decode(old.flatten(0,1)).unflatten(0,g.shape)
        target = torch.cat(((old_y*g[...,None]).sum(1),old_y[row,selected]))
        predicted = torch.cat((soft[-b:],decoded[2*b+row,selected]))
        distill = ((predicted-target)/(1-t).repeat(2,1)).square().mean()/scale
        loss = clean+.2*overlap+.005*secant+.02*route+.002*distill
        loss.backward()
        opt.step()
        return torch.stack([clean,overlap,secant,route,distill]).detach()

    optimize(step,opt,rates,cfg.steps,'refine',every=500)


def run(name,cfg):
    folder = OUT/'real_refine'/cfg.tag/name
    folder.mkdir(exist_ok=True,parents=True)
    ds = load_data(name,cfg.device,root=cfg.source/'data/timeseries')
    d,ts,_,_,train = geometry(ds,folder)
    src = cfg.source/'log/timeseries'/GROUP[name]/name/f'x{ds.width}_z64/seed1'
    def load(path):
        return torch.load(path,map_location='cpu',weights_only=True)
    previous = MoE_BottleneckNet(ds.width,intrinsic_dim=d,n_experts=2*d)
    if GROUP[name]=='cnn':
        previous.autoencoder = TemporalNet(ds.C)
    previous.load_state_dict(load(src/f'K{2*d}D{d}/MoE/model.pth'))
    backbone = load(src/'model.pth')
    if any(not torch.equal(v,backbone[k]) for k,v in previous.autoencoder.state_dict().items()):
        raise ValueError('Backbones differ')
    previous.to(cfg.device).eval().requires_grad_(False)
    models = [('phase1',previous.autoencoder),('v7',previous)]
    for label in ['refined']+(['v7_more'] if cfg.control_epochs else []):
        settings = dict(seed=cfg.seed,name=name,d=d,ts=ts)
        if label=='refined':
            settings.update(steps=cfg.steps,batch=cfg.batch,nn=cfg.nn)
        else:
            settings.update(epochs=cfg.control_epochs)
        path = folder/f'{label}.pth'
        net = copy.deepcopy(previous)
        net.moe.requires_grad_(True)
        if path.exists():
            state = load(path)
            if state['args']!=settings:
                raise ValueError(f'Incompatible settings for {path}. Choose a new tag.')
            net.load_state_dict(state['model'])
        else:
            torch.manual_seed(cfg.seed)
            if label=='refined':
                draws = training_draws(ds,cfg.steps,cfg.batch,cfg.seed)
                fit(net,previous,train.to(cfg.device),draws,ts,cfg)
                del draws
            else:
                continue_v7(ds,net,cfg.control_epochs,cfg.seed,ts)
            save_state(path,dict(model=net.state_dict(),args=settings))
        models.append((label,net.eval()))

    # Identical held-out ranks, graph and generation protocol as real_check.py.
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
    rows = [dict(name=name,group=GROUP[name],K=2*d,d=d,n_train_pool=len(ds.train),
                 **evaluate(label,net,test,ds.C,edges,ts,truth,noise)) for label,net in models]
    filename = 'reconstruction.csv' if cfg.skip_generation else 'scores.csv'
    with (folder/filename).open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('names',nargs='+',choices=GROUP)
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    p.add_argument('--steps',type=int,default=2880)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--nn',type=int,default=40)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--skip-generation',action='store_true')
    p.add_argument('--test-size',type=int,default=8192)
    p.add_argument('--control-epochs',type=int,default=0)
    args = p.parse_args()
    if args.batch<4 or args.batch%4 or args.control_epochs<0 or args.steps<6:
        p.error('Provide a multiple-of-four batch size, >=6 steps, and nonnegative control epochs.')
    torch.set_num_threads(2)
    for system in args.names:
        run(system,args)
