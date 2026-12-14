"""Run the original noisy sampler and tangent audit after the common inverse fit."""
import argparse
from pathlib import Path

import torch

from pilot import OUT,ROOT
from compact_test import paired
from coverage_probe import checkpoint
from domain_bound import build
from domain_eval import mesh
from overlap_inverse import design,frequency,solve
from pair_eval import groups,samples
from report import table
from tangent_direct import data
from tangent_eval import scores
from topology import _mesh
from verify import evaluate


@torch.no_grad()
def run(cfg):
    state = checkpoint(OUT/cfg.tag/'model.pth')
    cfg.name = state['name']
    early,p = data(cfg)
    saved = OUT/cfg.saved/'0.35'
    dest = OUT/cfg.dest
    dest.mkdir(exist_ok=False,parents=True)
    net = build(torch.nn.Identity(),state,saved,cfg.device).double()
    x = net.autoencoder.coordinates(p.raw)
    args = design(net.moe,x,state['d'])
    omega = net.autoencoder.dec.omega
    results = {}
    for mode,w in [('same_jet',omega),('wide_jet',frequency(omega,state['seed']))]:
        results[mode] = (w,solve(args,w,True,False))
    del net,args
    seq,factor = groups(cfg,p)
    test = seq['test'].to(p.a)
    small = test[torch.linspace(0,len(test)-1,512,device=test.device).long()]
    for mode,(w,readout) in results.items():
        path = dest/mode
        path.mkdir()
        # Restore Phase 1 to its original precision and device after the CPU audit.
        net = build(early.float().to(cfg.device),state,saved,cfg.device)
        base = build(early,state,saved,cfg.device)
        net.autoencoder.dec.omega,net.autoencoder.dec.readout = w,readout
        v0,v = paired(base,net,small,factor)
        scores(net,seq,factor,cfg.name,path)
        sample = samples(net,cfg,p,test,factor)
        table(path/'sample.csv',[dict(v_before=v0,v_after=v,norm=float(readout.norm()),**sample)])
        print(mode,v0,v,sample['soft_w1'],sample['hard_w1'],flush=True)
        del base
        result = mesh(net.double(),p,cfg.name,cfg.device)
        q = torch.as_tensor(p.info['ds'].projection_matrix,dtype=torch.double)
        points = torch.as_tensor(_mesh(cfg.name,96)[0])@q.T
        summary = evaluate(net,points)
        table(path/'mesh.csv',[dict(**result,**summary)])
        print(mode,result['domain_bad'],result['soft_bad'],summary['max_secant'],flush=True)
        del net


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('saved')
    p.add_argument('dest')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args())
