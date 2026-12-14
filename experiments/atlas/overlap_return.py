"""Correct the inverse using the d-dimensional code alone, without routing again."""
import argparse
from pathlib import Path

import torch
from torch import nn

from pilot import OUT,ROOT
from coverage_probe import checkpoint
from domain_bound import build
from overlap_inverse import Clean,design,frequency,outputs,solve
from overlap_residual import points,decompose
from report import table
from step_overlap import overlap
from tangent_direct import data
from verify import encode


class Return(nn.Module):
    def __init__(self,encoder,decoder,shared,radius,steps):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.shared = shared
        self.radius = max(radius,1.e-6)
        self.steps = steps

    def forward(self,z):
        # In normalized observation coordinates the frozen endpoint is h=8*x.
        u = z
        for _ in range(self.steps):
            recovered = self.encoder(8*self.shared(self.decoder(u)))
            delta = u-recovered
            r = (delta.square().sum(1,keepdim=True)+1.e-24).sqrt()/self.radius
            scale = torch.where(r<=1.,1.,(1.+(r-1.).tanh())/r)
            u = z+scale*delta
        return self.decoder(u)


def attach(net,x,steps):
    h = 8*x
    s = net.moe.gate(h)
    support = s.amax(1,keepdim=True)-s<.5
    shared = net.autoencoder.dec
    for k,e in enumerate(net.moe.experts):
        z = e.encoder(h[support[:,k]])
        y = e.encoder(8*shared(e.decoder(z)))
        radius = 2*float((y-z).norm(dim=1).max())
        e.decoder = Return(e.encoder,e.decoder,shared,radius,steps)


def fit(state,saved,raw,device,mode):
    net = build(nn.Identity(),state,saved,device).double()
    x = net.autoencoder.coordinates(raw)
    dec = net.autoencoder.dec
    if mode=='wide':
        dec.omega = frequency(dec.omega,state['seed'])
    if mode!='base':
        args = design(net.moe,x,state['d'])
        dec.readout = solve(args,dec.omega,True,False)
    attach(net,x,0)
    return net


@torch.no_grad()
def run(cfg):
    state = checkpoint(OUT/cfg.tag/'model.pth')
    cfg.name = state['name']
    _,p = data(cfg)
    dest = OUT/cfg.dest
    dest.mkdir(exist_ok=False,parents=True)
    records = []
    for mode in cfg.modes:
        net = fit(state,OUT/cfg.saved/'0.35',p.raw,cfg.device,mode)
        net.autoencoder.enc = Clean()
        net.cpu()
        test,basis = points(p,cfg.name)
        h = encode(net,test)
        g = net.moe.gate(h)
        for steps in cfg.steps:
            for e in net.moe.experts:
                e.decoder.steps = steps
            pred = torch.cat([net.autoencoder.decode(q) for q in
                              outputs(net.moe,h).flatten(0,1).split(4096)]).unflatten(0,g.shape)
            err = (pred-test[:,None]).norm(dim=2)
            radius = (test-test.mean(0)).norm()/len(test)**.5
            soft = (pred*g.softmax(1)[:,:,None]).sum(1)
            row = dict(name=cfg.name,seed=state['seed'],mode=mode,steps=steps,
                       hard=float(err.gather(1,g.argmax(1,keepdim=True)).norm()/len(test)**.5/radius),
                       soft=float((soft-test).norm()/len(test)**.5/radius),
                       maximum=float(err[g.amax(1,keepdim=True)-g<.5].max()/radius),
                       **decompose(net,test,basis))
            print(cfg.name,state['seed'],mode,steps,row['lost'],row['soft'],flush=True)
            if steps in cfg.differential:
                row.update(overlap(net,test))
                print('differential',row['triple_c1_max'],row['roundtrip_max'],flush=True)
            records.append(row)
    table(dest/'return.csv',records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('saved')
    p.add_argument('dest')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    p.add_argument('--modes',nargs='+',choices=['base','same','wide'],default=['base','same','wide'])
    p.add_argument('--steps',type=int,nargs='+',default=[0,1,3])
    p.add_argument('--differential',type=int,nargs='*',default=[])
    torch.set_num_threads(1)
    run(p.parse_args())
