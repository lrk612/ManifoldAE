"""Measure regressions off the clean feature span after chart repair."""
import argparse
from pathlib import Path

import torch
from torch import nn

from pilot import OUT,ROOT
from coverage_probe import checkpoint
from domain_repair import model
from pair_eval import groups,samples
from compact_test import paired
from report import table
from tangent_eval import scores
from tangent_direct import data
from verify import encode


def projector(x):
    # Numerical rank of the empirical feature span at input precision.
    _,s,vt = torch.linalg.svd(x.double(),full_matrices=False)
    keep = s>s[0]*max(x.shape)*torch.finfo(torch.float32).eps
    return vt[keep].T@vt[keep],int(keep.sum())


class Project(nn.Module):
    def __init__(self,enc,basis):
        super().__init__()
        self.enc = enc
        self.register_buffer('matrix',basis)

    def forward(self,x,sigma):
        h = self.enc(x,sigma)
        return h@self.matrix


def load(early,state,folder,device):
    net = model(early.float(),state,device)
    u = checkpoint(folder/'update.pth')
    net.moe.load_state_dict(u['moe'])
    net.autoencoder.dec.readout = u['readout'].to(device)
    return net


@torch.no_grad()
def bands(net,x,factor,project):
    gen = torch.Generator(device=x.device).manual_seed(213)
    for t in (.80,.85,.90,.95,.97,.98,.99):
        time = x.new_full((len(x),1),t)
        noise = torch.randn(x.shape,device=x.device,dtype=x.dtype,generator=gen)
        noisy = x*t+(1-t)*noise
        base = net.autoencoder
        h = base.encode(noisy,time)
        projected = h@project.to(h)
        rec = dict(time=t,off=float((projected-h).norm(dim=1).square().mean().sqrt()))
        for key,value in [('raw',h),('span',projected)]:
            f,g = net.moe.expert_outputs(value)
            pred = base.decode(f.flatten(0,1)).unflatten(0,g.shape)
            err = ((pred-x[:,None])*factor/(1-t)).square().mean(2)
            risk = (g*err).sum(1)
            owner = err.gather(1,g.argmax(1,keepdim=True))
            rec.update({key:float(risk.mean()),key+'_max':float(risk.max()),
                        key+'_top1':float(owner.mean())})
        yield rec


@torch.no_grad()
def run(cfg):
    state = checkpoint(OUT/cfg.tag/'model.pth')
    cfg.name = state['name']
    early,p = data(cfg)
    seq,factor = groups(cfg,p)
    x = seq['test'].to(p.a)
    small = x[torch.linspace(0,len(x)-1,512,device=x.device).long()]
    for strength in cfg.strength:
        path = OUT/cfg.saved/f'{strength:g}'
        dest = OUT/cfg.dest/f'{strength:g}'
        dest.mkdir(parents=True,exist_ok=False)
        net = load(early,state,path,cfg.device)
        ref = model(early,state,cfg.device)
        project,rank = projector(net.autoencoder.coordinates(p.raw))
        w = torch.cat([e.encoder[-1].weight for e in net.moe.experts])
        init = torch.cat([e.encoder[-1].weight for e in ref.moe.experts])
        info = dict(rank=rank,initial=float(init.norm()),change=float((w-init).norm()),
                    readout=float(net.autoencoder.dec.readout.norm()))
        values = list(bands(net,small,factor,project))
        table(dest/'noise.csv',values)
        before = encode(net,small)
        net.autoencoder.enc = Project(net.autoencoder.enc,project)
        change = float((encode(net,small)-before).abs().max())
        ref = load(early,state,path,cfg.device)
        ref.autoencoder.enc = Project(ref.autoencoder.enc.enc,project)
        pre,post = paired(ref,net,small,factor)
        print(cfg.name,strength,rank,'change',change,'norm',info['change'],'v',pre,post,flush=True)
        scores(net,seq,factor,cfg.name,dest)
        record = dict(**info,clean_change=change,v_before=pre,v_after=post,
                      **samples(net,cfg,p,x,factor))
        table(dest/'sample.csv',[record])
        print('samples',record['soft_w1'],record['hard_w1'],flush=True)


if __name__=='__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('tag')
    args.add_argument('saved')
    args.add_argument('dest')
    args.add_argument('--strength',type=float,nargs='+',default=[.35])
    args.add_argument('--source',type=Path,default=ROOT)
    args.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(args.parse_args())
