"""Refit only the common inverse. All experts, logits, frequencies and calibration stay fixed."""
import argparse
from pathlib import Path

import torch

from pilot import OUT,ROOT
from compact_model import features
from coverage_probe import checkpoint
from learn import experts
from path_fit import pool
from prior import graph
from report import table
from tangent_direct import data,restore

MODES = ('flat','taper','core','secant')


def training(net,p,state,dest):
    raw = p.raw.cpu()
    if state['d']==1:
        raw,ids = pool(raw,'expand',dest)
        if ids is not None:
            raw = raw[ids]
    base = net.autoencoder
    x = base.coordinates(raw.to(p.raw))
    if len(x)!=state['n'] or x.mean(0).norm()>1.e-5:
        raise ValueError('Different training sample or projection.')
    # Match the clean feature construction at fitting time, including float precision.
    h = torch.cat([base.enc(b,b.new_full((len(b),1),.01/(.99*base.radius)))
                   for b in x.split(128)]).float()
    scores = net.moe.gate(h)
    gap = scores.amax(1,keepdim=True)-scores
    i,k = (gap<6).nonzero(as_tuple=True)
    f = experts(net.moe,h)[0][i,k].double()
    design = features(f,base.dec.omega)
    return x,i,k,gap[i,k].double(),design


def weights(gap,mode):
    if mode=='flat':
        return torch.ones_like(gap)
    if mode not in MODES:
        raise ValueError('Unknown weighting rule.')
    rate,floor = (1.,.01) if mode=='taper' else (4.,.0001)
    return floor+(1.-floor)*torch.exp(-rate*(gap-.5).clamp_min(0.))


def edges(x,i,k,count=6):
    # Use only points in the current training fold. No edges to held-out rows.
    ids,inverse = i.unique(sorted=True,return_inverse=True)
    idx = graph(x[ids].cpu().numpy(),count)[1]
    nbr = torch.as_tensor(idx,device=x.device)
    lookup = k.new_full((len(ids),int(k.max())+1),-1)
    lookup[inverse,k] = torch.arange(len(i),device=i.device)
    j = lookup[nbr[inverse],k[:,None]]
    a,b = torch.where(j>=0)
    return a,j[a,b]


def solve(x,i,k,gap,design,mode,neighbors=6):
    y = x[i]
    w = weights(gap,mode)
    gram = design.T@(design*w[:,None])
    rhs = design.T@(y*w[:,None])
    if mode=='secant':
        a,b = edges(x,i,k,neighbors)
        for u,v in zip(a.split(4096),b.split(4096)):
            dx = y[u]-y[v]
            scale = .05**2/(dx.square().sum(1)+.01**2)
            r = (scale*torch.minimum(w[u],w[v])/neighbors)[:,None]
            diff = design[u]-design[v]
            gram += diff.T@(r*diff)
            rhs += diff.T@(r*dx)
    gram.diagonal().add_(1.e-7)
    return torch.linalg.solve(gram,rhs)


def split(ids,n,seed):
    # A training observation may occur in multiple experts. Keep these rows together.
    perm = torch.randperm(n,generator=torch.Generator().manual_seed(seed)).to(ids.device)
    return perm[ids]%5==0


def validate(x,i,k,gap,design,seed):
    hold = split(i,len(x),seed)
    use = ~hold
    rows = []
    for mode in MODES:
        w = solve(x,i[use],k[use],gap[use],design[use],mode)
        err = (design[hold]@w-x[i[hold]]).norm(dim=1)
        delta = gap[hold]
        row = dict(mode=mode,n=int(hold.sum()))
        for key,mask in [('inner',delta<.5),('overlap',(delta>0)&(delta<.5)),
                         ('ring',(delta>=.5)&(delta<2.)),('outer',delta>=2.)]:
            e = err[mask]
            row[key+'_n'] = len(e)
            if len(e):
                row[key] = float(e.square().mean().sqrt())
                row[key+'_max'] = float(e.max())
        rows.append(row)
    return rows


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('dest')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    p.add_argument('--modes',nargs='+',default=MODES,choices=MODES)
    return p.parse_args()


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.dest
    dest.mkdir(exist_ok=False,parents=True)
    state = checkpoint(OUT/cfg.tag/'model.pth')
    cfg.name = state['name']
    early,p = data(cfg)
    net = restore(early,state,False).to(cfg.device)
    args = training(net,p,state,dest)
    valid = validate(*args,seed=state['seed'])
    table(dest/'validation.csv',valid)
    # Check the uniform normal equations recover the archived inverse on training inputs.
    dec = net.autoencoder.dec
    matched = solve(*args,'flat')
    diff = float((args[-1]@(matched-dec.readout)).abs().max())
    print('matched uniform',diff,flush=True)
    if not diff<=1.e-5:
        raise ValueError('Readout input mismatch.')
    for mode in cfg.modes:
        path = dest/mode
        path.mkdir()
        readout = dec.readout if mode=='flat' else solve(*args,mode)
        err = (args[-1]@readout-args[0][args[1]]).norm(dim=1)
        inside = err[args[3]<.5]
        row = dict(tag=cfg.tag,mode=mode,match=diff,n=len(err),inner=len(inside),
                   rms=float(inside.square().mean().sqrt()),worst=float(inside.max()),
                   norm=float(readout.norm()))
        table(path/'fit.csv',[row])
        print(mode,row['rms'],row['worst'],flush=True)
        torch.save(readout.cpu(),path/'readout.pth')


if __name__=='__main__':
    torch.set_num_threads(1)
    run(arguments())
