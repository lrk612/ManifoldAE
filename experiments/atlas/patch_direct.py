"""Control without local expert coordinates. Reuse only the fitted input patches."""
import argparse
from pathlib import Path

import torch
from torch import nn

from pilot import OUT,ROOT
from coverage_probe import checkpoint
from patch_model import Model
from patch_eval import tracks,generate
from patch_run import data
from report import table


def projection(enc,x,sigma):
    """Mix local quadratic predictions directly in observation space."""
    c,v,b = enc.c,enc.v,enc.acc
    dist = x.square().sum(1,keepdim=True)+c.square().sum(1)-2*(x@c.T)
    t = x@v.T-(c*v).sum(1)
    p = .5*(t.square()-enc.off.T)
    a = x@b.T-(c*b).sum(1)-t*(v*b).sum(1)
    normal = dist-t.square()-2*p*a+p.square()*b.square().sum(1)
    width = sigma.square()+(.5*enc.step**2)**2
    w = (-.5*(normal/width+t.square()/(sigma.square()+enc.step**2))).softmax(1)
    return w@c+(w*t)@v+(w*p)@b


class Direct(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.autoencoder = base

    def forward(self,x,t,hard=False):
        base = self.autoencoder
        q = base.coordinates(x.double()/t.double())
        sigma = (1.-t.double())/(t.double()*base.radius)
        y = projection(base.enc,q,sigma)
        return (base.q+base.radius*(y@base.axes.T)).to(x),x.new_ones((len(x),1,1))


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag/'direct.csv'
    if dest.exists():
        raise FileExistsError(dest)
    early,_,info,center,scale = data(cfg)
    seq,factor = tracks(cfg.name,info,center,scale)
    state = checkpoint(dest.parent/'denoise.pth')
    if state['name']!=cfg.name or state['mode']!='jet':
        raise ValueError('Expected a quadratic encoder on the requested system.')
    model = Model.restore(early,state).to(cfg.device)
    direct = Direct(model.autoencoder).eval()
    rows = []
    for part,t in seq.items():
        errors = []
        for x in t.split(128):
            x = x.to(cfg.device)
            y = direct(.99*x,x.new_full((len(x),1),.99))[0]
            errors.append((y-x).square().mean(1).sqrt()*factor)
        err = torch.cat(errors)
        row = dict(name=cfg.name,tag=cfg.tag,split=part,n=len(err),
                   rms=float(err.square().mean().sqrt()),worst=float(err.max()),bad=int((err>.05).sum()))
        if part=='test':
            row['w1'] = generate(direct,cfg.name,t.to(cfg.device),factor,state['start'])['soft_w1']
        print(row,flush=True)
        rows.append(row)
    table(dest,rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('lo','cylinder','circle'))
    p.add_argument('tag')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args())
