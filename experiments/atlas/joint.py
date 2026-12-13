"""Jointly learn routes and experts from admissible training neighborhoods."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from pilot import OUT, ROOT, load, prepare, save_state
from coverage_probe import fields, checkpoint, pde
from learn import experts
from optimization import optimize
from prior import graph
from verify import encode
from report import table
from flow_test import heldout
from joint_eval import evaluate


def closed_graph(x,k):
    """Pad a symmetric training graph with copies of the anchor, including itself."""
    i = torch.arange(len(x),device=x.device)[:,None]
    if k==0:
        return i
    adj,_ = graph(x.cpu().numpy(),k)
    degree = np.diff(adj.indptr)
    nodes = i.expand(-1,1+int(degree.max())).clone()
    mask = torch.arange(nodes.shape[1],device=x.device)[None,:]<torch.as_tensor(degree,device=x.device)[:,None]
    nodes[mask] = torch.as_tensor(adj.indices,device=x.device,dtype=torch.long)
    return nodes


def targets(error,prior,nodes,tol=.05):
    """Use prior preferences on feasible charts. If none pass, repair the least bad chart."""
    cost,col = error[nodes].max(1)
    worst = nodes.gather(1,col)
    allowed = cost<=tol
    feasible = allowed.any(1,keepdim=True)
    repair = F.one_hot(cost.argmin(1),prior.shape[1]).bool()
    keep = torch.where(feasible,allowed,repair)
    target = prior.masked_fill(~keep,-torch.inf).softmax(1)
    critical = ((prior.amax(1,keepdim=True)-prior<.5)&~allowed).any(1)
    return target,worst,critical


def fit(net,x,ts,scale,k,cfg):
    torch.manual_seed(cfg.seed)
    net.requires_grad_(False)
    base,moe = net.autoencoder,net.moe
    teacher = copy.deepcopy(moe)
    h = encode(net,x)
    prior = teacher.gate(h)
    nodes = closed_graph(x,k)
    n,b = len(x),cfg.batch
    row = torch.arange(b,device=x.device)
    goal = torch.empty_like(prior)
    worst = torch.empty_like(prior,dtype=torch.long)
    bank = torch.arange(n,device=x.device)

    # Refresh detached assignments without changing the tensors captured by CUDA.
    @torch.no_grad()
    def refresh(fraction):
        if round(fraction*cfg.steps)%250:
            return
        errors = []
        for sub,pts in zip(h.split(512),x.split(512)):
            f,_ = experts(moe,sub)
            y = base.decode(f.flatten(0,1)).unflatten(0,f.shape[:2])
            errors.append((y-pts[:,None]).square().mean(-1).sqrt()*scale)
        q,j,critical = targets(torch.cat(errors),prior,nodes)
        goal.copy_(q)
        worst.copy_(j)
        ids = torch.where(critical)[0]
        seq = torch.arange(n,device=x.device)
        bank.copy_(ids[seq%len(ids)] if len(ids) else seq)
        print('training conflicts',len(ids),flush=True)

    refresh(0.)
    rates = [.0005,.00025]
    groups = [dict(params=m.requires_grad_(True).parameters(),lr=x.new_tensor(lr))
              for m,lr in zip((moe.gate,moe.experts),rates)]
    opt = torch.optim.Adam(groups,fused=True,capturable=x.is_cuda)

    def step():
        opt.zero_grad(set_to_none=True)
        u = torch.randint(n,(b,),device=x.device)
        i = torch.where(row<b//2,bank[u],u)
        q = goal[i]
        # The same random draws are used for pointwise and neighborhood assignments.
        branch = (q.cumsum(1)<torch.rand((b,1),device=x.device)).sum(1).clamp_max(q.shape[1]-1)
        j = worst[i,branch]
        t = ts+(.99-ts)*torch.rand((b,1),device=x.device)
        noisy = base.encode(t*x[u]+(1-t)*torch.randn_like(x[u]),t)
        clean,perturbed = moe.gate(torch.cat([h[i],noisy])).chunk(2)
        route = F.kl_div(clean.log_softmax(1),q,reduction='batchmean')
        old = teacher.gate(noisy).softmax(1)
        stable = F.kl_div(perturbed.log_softmax(1),old,reduction='batchmean')
        a,z,v = experts(moe,torch.cat([h[i],h[j],noisy]))[0].chunk(3)
        # A categorical draw estimates the per-expert denoising loss.
        other = (old.cumsum(1)<torch.rand_like(t)).sum(1).clamp_max(old.shape[1]-1)
        ref = base.decode(experts(teacher,noisy)[0][row,other])
        y,w,pred = base.decode(torch.cat([a[row,branch],z[row,branch],v[row,other]])).chunk(3)
        rec = .5*((y-x[i]).square().mean()+(w-x[j]).square().mean())*scale**2
        distill = (pred-ref).square().mean()*scale**2
        loss = rec+.1*distill+.05**2*(route+stable)
        loss.backward()
        opt.step()
        return torch.stack([rec,distill,route,stable]).detach()

    optimize(step,opt,rates,cfg.steps,'joint',anneal=refresh,every=500,floor=.01)


def run(cfg):
    name = cfg.name
    folder = OUT/cfg.tag
    folder.mkdir(parents=True,exist_ok=False)
    if name=='ks':
        tracks,scale,models = fields(name,cfg,(cfg.start,))
        net = models[cfg.start].to(cfg.device).eval()
        raw = pde.load_data(name)['diffusion_train']
        stats = checkpoint(cfg.source/'log'/name/f'x{raw.shape[1]}_z64/seed1/normalization.pth')
        x = ((raw-stats['center'])/stats['scale']).to(cfg.device)
        state = checkpoint(OUT/'pde_transfer'/cfg.start/'ks_refined.pth')
        ts = state['ts']
    else:
        net = load(name,cfg.start,cfg.device)
        state = checkpoint(OUT/cfg.start/'lorenz.pth')
        if 'adapter' in state or state.get('data_seed',1)!=1:
            raise ValueError('Use an uncalibrated seed 1 checkpoint.')
        ds,train,_,ts,_ = prepare(name,1)
        x = train.to(cfg.device)
        scale = 1./(train-train.mean(0)).square().mean().sqrt().item()
    models = {'base':net}
    for k in cfg.neighbors:
        tag = f'n{k}'
        fitted = copy.deepcopy(net)
        fit(fitted,x,ts,scale,k,cfg)
        if any(not torch.equal(w,v) for w,v in zip(net.autoencoder.parameters(),fitted.autoencoder.parameters())):
            raise ValueError('Backbone changed.')
        models[tag] = fitted
        dest = folder/tag
        dest.mkdir()
        settings = dict(start=cfg.start,seed=cfg.seed,steps=cfg.steps,batch=cfg.batch,neighbors=k)
        save_state(dest/f'{name}.pth',dict(state,model=fitted.state_dict(),joint=settings))
    if name=='lorenz':
        tracks = heldout(ds).to(cfg.device)
    rows = evaluate(name,models,tracks,scale,x,2)
    table(folder/'scores.csv',[dict(start=cfg.start,**row) for row in rows])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('ks','lorenz'))
    p.add_argument('tag')
    p.add_argument('start')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--neighbors',type=int,nargs='+',default=[0,8])
    p.add_argument('--device',default='cuda')
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--batch',type=int,default=120)
    torch.set_num_threads(1)
    run(p.parse_args())
