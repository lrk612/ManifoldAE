"""Full sampling and differential audit at a fixed chart cover."""
import argparse
from pathlib import Path

import torch

from pilot import OUT,ROOT
from compact_test import paired
from coverage_probe import checkpoint
from domain_bound import build
from domain_eval import mesh
from overlap_inverse import Clean
from overlap_residual import points
from overlap_return import fit,Return
from pair_eval import groups,samples
from report import table
from step_overlap import overlap
from tangent_direct import data
from tangent_eval import scores
from verify import encode,evaluate


def inverse(early,state,saved,p,device):
    trained = fit(state,saved,p.raw,device,'wide')
    net = build(early,state,saved,device)
    shared = net.autoencoder.dec = trained.autoencoder.dec
    for e,src in zip(net.moe.experts,trained.moe.experts):
        e.decoder = Return(e.encoder,e.decoder,shared,src.decoder.radius,1)
    return net


@torch.no_grad()
def check(net,cfg,p,dest):
    # Only the endpoint evaluation uses the clean map. Leave diffusion untouched.
    net.double()
    x,_ = points(p,cfg.name)
    q = x[:64].to(cfg.device)
    exact = 8*net.autoencoder.coordinates(q)
    err = (encode(net,q)-exact).abs().max()
    if not err<=1.e-10:
        raise ValueError('Endpoint mismatch.')
    net.autoencoder.enc = Clean()
    row = mesh(net,p,cfg.name,cfg.device)
    net.autoencoder.enc = Clean()
    audit = evaluate(net,x)
    transition = overlap(net,x)
    record = dict(match=float(err),**row,**audit,**transition)
    print('geometry',record['outside'],record['triple_c1_max'],record['roundtrip_max'],
          record['domain_bad'],record['soft_bad'],record['max_secant'],flush=True)
    table(dest/'mesh.csv',[record])


@torch.no_grad()
def audit(cfg,construct=inverse):
    state = checkpoint(OUT/cfg.tag/'model.pth')
    cfg.name = state['name']
    early,p = data(cfg)
    saved = OUT/cfg.saved/'0.35'
    dest = OUT/cfg.dest
    dest.mkdir(exist_ok=False,parents=True)
    net = construct(early,state,saved,p,cfg.device)
    seq,factor = groups(cfg,p)
    test = seq['test'].to(p.a)
    small = test[torch.linspace(0,len(test)-1,512,device=test.device).long()]
    base = build(early,state,saved,cfg.device)
    v0,v = paired(base,net,small,factor)
    del base
    scores(net,seq,factor,cfg.name,dest)
    sample = samples(net,cfg,p,test,factor)
    table(dest/'sample.csv',[dict(name=cfg.name,seed=state['seed'],v_before=v0,v_after=v,**sample)])
    print('noise',v0,v,sample['soft_w1'],sample['hard_w1'],flush=True)
    check(net,cfg,p,dest)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('saved')
    p.add_argument('dest')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    return p


if __name__=='__main__':
    audit(arguments().parse_args())
