"""Transfer the chart step to original ReLU and temporal convolutional models."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch

from pilot import ROOT,OUT,MoE_BottleneckNet
from chart_step import Updated
from coverage_probe import checkpoint,counts
from pde.evaluate import SAMPLES,generation_distance,sample
from real_check import GROUP,TemporalNet,heldout_edges,load_data
from report import table
from step_eval import same_cover,explicit
from verify import encode


def edge_counts(x,residual,edges):
    bad,n = 0,0
    i,j = edges
    size = min(8192,max(1,2**23//x.shape[1]))
    for u,v in zip(i.split(size),j.split(size)):
        dx = (x[u]-x[v]).norm(dim=1)
        dr = (residual[u]-residual[v]).norm(dim=1)
        bad += int((dr>=dx).sum())
        n += len(u)
    return n,bad


@torch.no_grad()
def guard(net,x,edges=None,scale=1.):
    """With imperfect initial charts, require no increase on three training metrics."""
    i,j = heldout_edges(x,40) if edges is None else edges
    size = 64 if x.shape[1]>1024 else 256
    h = encode(net,x) if size==256 else torch.cat([encode(net,t) for t in x.split(size)])
    s = net.moe.gate(h)
    use = s.amax(1,keepdim=True)-s<.5
    rows = []
    for k,e in enumerate(net.moe.experts):
        mask = use[:,k]
        idx = torch.where(mask)[0]
        sub = mask[i]&mask[j]
        ids = mask.long().cumsum(0)-1
        edges = (ids[i[sub]],ids[j[sub]])
        xk = x[mask]
        selected = None
        if len(idx):
            z,dz = (torch.cat(v) for v in zip(*[
                e.encoder.proposal(b,b.new_full((len(b),1),.99)) for b in h[mask].split(size)]))
            for a in (0.,1.,.5,.25,.125):
                if size==256:
                    y = net.autoencoder.decode(e.decoder(z+a*dz))
                else:
                    y = torch.cat([net.autoencoder.decode(e.decoder(v)) for v in (z+a*dz).split(size)])
                err = y-xk
                rms = err.square().mean(1).sqrt()*scale
                n,bad = edge_counts(xk,err,edges)
                stats = (int((rms>.05).sum()),bad,float(rms.square().mean().sqrt()))
                if a==0:
                    old = stats
                elif all(p<=q for p,q in zip(stats,old)):
                    selected = (a,stats)
                    break
            a,new = selected or (0.,old)
        else:
            a,n,old,new = 0.,0,(0,0,None),(0,0,None)
        e.encoder.strength = a
        rows.append(dict(expert=k,sites=len(idx),edges=n,alpha=a,errors=old[0],bad=old[1],rms=old[2],
                         next_errors=new[0],next_bad=new[1],next_rms=new[2]))
    return rows


@torch.no_grad()
def evaluate(net,x,edges,scale=1.):
    i,j = edges
    residual,logits = [],[]
    for u in x.split(64 if x.shape[1]>1024 else 256):
        h = encode(net,u)
        logits.append(net.moe.gate(h))
        y = torch.stack([net.autoencoder.decode(e(h)[0]) for e in net.moe.experts],1)
        residual.append(y-u[:,None])
    r,s = torch.cat(residual),torch.cat(logits)
    err = r.square().mean(2).sqrt()*scale
    soft = (s.softmax(1)[:,:,None]*r).sum(1)
    use = s.amax(1,keepdim=True)-s<.5
    n,bad = 0,0
    for k in range(s.shape[1]):
        keep = use[i,k]&use[j,k]
        a,b = edge_counts(x,r[:,k],(i[keep],j[keep]))
        n += a
        bad += b
    return dict(n=len(x),edges=len(i),soft=float(soft.square().mean().sqrt())*scale,
                secants=n,bad=bad,**counts(err,s,edges))


@torch.no_grad()
def run(name,cfg,*,update=None,builder=None):
    folder = OUT/cfg.tag/name
    folder.mkdir(parents=True,exist_ok=False)
    ds = load_data(name,cfg.device,root=cfg.source/'data/timeseries')
    state = checkpoint(OUT/'real_refine/matched'/name/'refined.pth')
    d,ts = (state['args'][k] for k in ('d','ts'))
    net = MoE_BottleneckNet(ds.width,intrinsic_dim=d,n_experts=2*d)
    if GROUP[name]=='cnn':
        net.autoencoder = TemporalNet(ds.C)
    net.load_state_dict(state['model'])
    net = net.to(cfg.device).eval().requires_grad_(False)

    def subset(split,seed):
        idx = np.random.default_rng(seed).choice(len(split),min(len(split),8192),replace=False)
        return ds.from_ranks(split,idx).to(cfg.device)

    train = subset(ds.train,1)
    full = Updated(copy.deepcopy(net),train).eval() if update is None else update(net,train)
    checked = copy.deepcopy(full)
    table(folder/'guard.csv',guard(checked,train))
    models = dict(base=net,step=full,relative=checked)
    if builder is not None:
        models,log = builder(checked,train)
        table(folder/'fit.csv',log)
    x = subset(ds.test,20261213)
    edges = heldout_edges(x,40)
    count = len(ds.test)
    precision = torch.float64 if count>2**24 else torch.float32
    ids = torch.linspace(0,count-1,SAMPLES,device=cfg.device,dtype=precision).long()
    truth = ds.from_ranks(ds.test,ids.cpu().numpy()).to(cfg.device)
    noise = torch.randn(truth.shape,generator=torch.Generator().manual_seed(20261129)).to(cfg.device)
    diff = same_cover(models,x[:128],ts)
    rows = []
    for tag,model in models.items():
        row = dict(name=name,group=GROUP[name],K=2*d,d=d,tag=tag,soft_check=diff[tag],
                   noisy_check=explicit(model,train[:128],ts),**evaluate(model,x,edges))
        if rows and any(row[k]!=rows[0][k] for k in ('n','edges','secants','switches')):
            raise ValueError('The chart cover changed.')
        for hard,key in [(False,'soft_w1'),(True,'hard_w1')]:
            y,_ = sample(model,noise,ts,hard)
            row[key] = generation_distance(truth,y)
        print(name,tag,row['owner_rms'],row['soft'],row['bad'],row['actual_pair'],flush=True)
        rows.append(row)
    table(folder/'scores.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('names',nargs='+',choices=GROUP)
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    cfg = p.parse_args()
    torch.set_num_threads(1)
    for name in cfg.names:
        run(name,cfg)
