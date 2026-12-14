"""Smoothly attenuate inverse corrections when their starting residuals are large."""
import math
import torch
from torch import nn

from pilot import OUT
from coverage_probe import checkpoint
from domain_bound import build
from implicit_check import trained,Projected
from implicit_grid import audit
from inverse_audit import arguments
from overlap_inverse import Clean
from overlap_residual import points
from report import table
from step_probe import probe
from tangent_direct import data


def weight(delta,radius):
    # Squared distance in the appropriate coordinates. Flat near the origin.
    if not (math.isfinite(radius) and radius>0):
        raise ValueError('Expected a finite positive radius.')
    return 1./(1.+(delta.square().sum(1,keepdim=True)/radius**2)**3)


class Trust(nn.Module):
    def __init__(self,decoder,level,limit):
        super().__init__()
        self.decoder = decoder
        self.level = level
        self.limit = limit

    def forward(self,f):
        y = self.decoder(f)
        delta = (self.level(y)-y).to(f)
        return y+weight(delta,self.limit)*delta


class Local(nn.Module):
    def __init__(self,encoder,decoder,shared,radius,steps,scale):
        super().__init__()
        self.encoder,self.decoder,self.shared = encoder,decoder,shared
        self.radius,self.steps,self.scale = radius,steps,scale

    def forward(self,z):
        u = z
        for n in range(self.steps):
            y = self.shared(self.decoder(u))
            delta = u-self.encoder(8*y)
            if n==0:
                trust = weight(delta,self.radius*self.scale)
            # Trust depends on the original code and its first return only.
            length = (delta.square().sum(1,keepdim=True)+1.e-24).sqrt()/self.radius
            bounded = torch.where(length<=1.,1.,(1.+(length-1.).tanh())/length)
            u = z+trust*bounded*delta
        return self.decoder(u)


def guarded(early,state,saved,p,device,steps=7,scale=1.,source=None):
    if not (math.isfinite(scale) and scale>0):
        raise ValueError('Expected a finite positive trust scale.')
    if source is None:
        source,_ = trained(state,saved,p,device,.1,.02)
    net = build(early,state,saved,device)
    old = source.autoencoder.dec
    if isinstance(old,Projected):
        shared = net.autoencoder.dec = Trust(old.decoder,old.level,.05*scale)
        for e,teacher in zip(net.moe.experts,source.moe.experts):
            e.decoder = Local(e.encoder,e.decoder,shared,teacher.decoder.radius,steps,scale)
    else:
        net.autoencoder.dec = old
    return net


@torch.no_grad()
def run(cfg):
    state = checkpoint(OUT/cfg.tag/'model.pth')
    cfg.name = state['name']
    _,p = data(cfg)
    saved = OUT/cfg.saved/'0.35'
    dest = OUT/cfg.dest
    dest.mkdir(exist_ok=False,parents=True)
    source,record = trained(state,saved,p,cfg.device,.1,.02)
    table(dest/'constraint.csv',[record])
    tests = []
    large = points(p,cfg.name,384)[0].to(cfg.device)
    x,b = [v.to(cfg.device) for v in points(p,cfg.name,128)]
    for scale in cfg.scale:
        net = guarded(nn.Identity(),state,saved,p,cfg.device,scale=scale,source=source).double()
        net.autoencoder.enc = Clean()
        entry = audit(net,large)
        print('dense',cfg.name,state['seed'],scale,entry,flush=True)
        stats = probe(net,x,b)
        print('derivative',stats['soft_max'],stats['soft_bad'],stats['domain_max'],flush=True)
        tests.append(dict(name=cfg.name,seed=state['seed'],scale=scale,**entry,
                          **{'mesh_'+k:v for k,v in stats.items()}))
    table(dest/'test.csv',tests)


if __name__=='__main__':
    parser = arguments()
    parser.add_argument('--scale',type=float,nargs='+',default=[1.,.5])
    run(parser.parse_args())
