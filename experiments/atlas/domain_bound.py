"""Bound a learned coordinate correction outside its training scale."""
import argparse
from pathlib import Path

import torch
from torch import nn

from pilot import OUT,ROOT
from compact_test import paired
from coverage_probe import checkpoint
from domain_noise import load
from domain_repair import model
from domain_eval import mesh
from domain_sign import diagnose
from pair_eval import groups,samples
from report import rows,table
from tangent_direct import data
from tangent_eval import scores
from verify import encode


class Bounded(nn.Module):
    """Exact corrected coordinates up to the radius. Smoothly saturate the increment."""
    def __init__(self,encoder,old,radius):
        super().__init__()
        self.encoder = encoder
        self.old = old
        self.radius = max(float(radius),1.e-6)

    def forward(self,h):
        mid = self.encoder[1](self.encoder[0](h))
        adjusted = self.encoder[2](mid)
        start = self.old(mid)
        step = adjusted-start
        length = (step.square().sum(-1,keepdim=True)+1.e-24).sqrt()
        scale = length/self.radius
        return torch.where(scale<=1.,adjusted,start+step*((1.+(scale-1.).tanh())/scale))


def build(early,state,path,device):
    net = load(early,state,path,device)
    base = model(early,state,device)
    report = rows(path/'fit.csv')
    if len(report)!=net.moe.n_experts:
        raise ValueError('Need a training correction scale for each expert.')
    for k,(a,b,r) in enumerate(zip(net.moe.experts,base.moe.experts,report)):
        if int(r['expert'])!=k:
            raise ValueError('Wrong correction scale.')
        if not torch.equal(a.encoder[0].weight,b.encoder[0].weight):
            raise ValueError('This control requires fixed feature functions.')
        a.encoder = Bounded(a.encoder,b.encoder[-1],2*float(r['move']))
    return net


@torch.no_grad()
def run(cfg):
    state = checkpoint(OUT/cfg.tag/'model.pth')
    cfg.name = state['name']
    dest = OUT/cfg.dest
    dest.mkdir(exist_ok=False,parents=True)
    path = OUT/cfg.saved/'0.35'
    early,p = data(cfg)
    seq,factor = groups(cfg,p)
    x = seq['test'].to(p.a)
    small = x[torch.linspace(0,len(x)-1,512,device=x.device).long()]
    net = build(early,state,path,cfg.device)
    ref = load(early,state,path,cfg.device)
    before,after = paired(ref,net,small,factor)
    # Compare exactly the same candidate coordinates before and after saturation.
    h = torch.cat([encode(net,b) for b in x.split(128)])
    g = net.moe.gate(h)
    gap = g.amax(1,keepdim=True)-g
    z,y = [torch.stack([e.encoder(h) for e in q.moe.experts],1) for q in (ref,net)]
    diff = (z-y).norm(dim=2)
    sites = int((gap<.5).sum())
    maxdiff = float(diff[gap<.5].max())
    print(cfg.name,'candidates',sites,maxdiff,'v',before,after,flush=True)
    scores(net,seq,factor,cfg.name,dest)
    sample = dict(sites=sites,candidate_change=maxdiff,overall_change=float(diff.max()),
                  v_raw=before,v=after,**samples(net,cfg,p,x,factor))
    table(dest/'sample.csv',[sample])
    print('W1',sample['soft_w1'],sample['hard_w1'],flush=True)
    net.double()
    items = diagnose(net,cfg.name,192)
    table(dest/'sign.csv',items)
    row = mesh(net,p,cfg.name,cfg.device)
    table(dest/'mesh.csv',[row])
    print('charts',sum(i['pl_pass'] for i in items),sum(i['reverse'] for i in items),
          row['domain_bad'],row['soft_bad'],row['both_ok'],row['transition_c1_max'],flush=True)


if __name__=='__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('tag')
    args.add_argument('saved')
    args.add_argument('dest')
    args.add_argument('--source',type=Path,default=ROOT)
    args.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(args.parse_args())
