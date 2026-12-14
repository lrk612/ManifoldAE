"""Late-stage atlas. Early sampling uses the unaltered Phase 1 denoiser."""
import argparse
from pathlib import Path

import torch
from torch import nn

from pilot import OUT,ROOT
from compact_model import fit_fourier,FourierDecoder
from core.model import MoE_AE
from learn import experts
from pair_pool import COUNTS,pool
from pair_train import MODES,transform,train
from patch_model import Model
from pilot import smooth
from report import table


class Shared(nn.Module):
    def __init__(self,p,source,dec):
        super().__init__()
        self.early = p.early
        self.dec = dec
        self.source = source
        q,m,_ = transform(p,source)
        for k,v in dict(center=q,mat=m,axes=p.axes,mean=p.mean,radius=p.radius).items():
            self.register_buffer(k,v)

    def encode(self,x,t):
        h = (self.early.encode(x,t) if self.source=='hidden' else
             ((x/t-self.mean)@self.axes)/self.radius)
        return (h-self.center)@self.mat

    def decode(self,f):
        return self.mean+self.radius*(self.dec(f)@self.axes.T)

    def forward(self,x,t):
        return self.early(x,t)


def restore(p,cfg,mode,folder):
    state = torch.load(folder/(mode+'.pth'),map_location=cfg.device,weights_only=True)
    if (state['source'],state['seed'],state['name'])!=(cfg.features,cfg.seed,cfg.name):
        raise ValueError('Mismatch between training and evaluation.')
    moe = smooth(MoE_AE(64,p.d,p.K),6.).to(p.a.device)
    moe.load_state_dict(state['moe'])
    dec = FourierDecoder(state['omega'],state['readout'])
    base = Shared(p,cfg.features,dec)
    for key in ('center','mat','mean','radius','axes'):
        setattr(base,key,state[key])
    return Model(base,moe).eval().requires_grad_(False)


def fit(cfg):
    folder = OUT/cfg.tag
    folder.mkdir(parents=True,exist_ok=False)
    p = pool(cfg)
    center,mat,h = transform(p,cfg.features)
    logs = []
    for mode in cfg.modes:
        moe = train(p,h,mode,cfg.steps,cfg.seed)
        with torch.no_grad():
            score = moe.gate(h)
            mask = score.amax(1,keepdim=True)-score<6.
            f,z = experts(moe,h)
            which = mask.nonzero()[:,1]
            # Interleave along coordinate 1 for a common training-only bandwidth check.
            dec,rows = fit_fourier(f[mask],p.a[:,None].expand_as(f)[mask],z[mask][:,0],which,cfg.seed)
            agreement = float((score.argmax(1)==p.scores.argmax(1)).float().mean())
            print('readout',mode,agreement,[r for r in rows if r['chosen']],flush=True)
            for r in rows:
                logs.append(dict(mode=mode,n=len(h),degree=p.degree,agreement=agreement,**r))
            state = dict(seed=cfg.seed,source=cfg.features,name=cfg.name,steps=cfg.steps,
                         center=center,mat=mat,axes=p.axes,mean=p.mean,radius=p.radius,
                         moe=moe.state_dict(),omega=dec.omega,readout=dec.readout)
            torch.save(state,folder/(mode+'.pth'))
    table(folder/'fit.csv',logs)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name',choices=COUNTS)
    parser.add_argument('tag')
    parser.add_argument('features',choices=('hidden','input'))
    parser.add_argument('--source',type=Path,default=ROOT)
    parser.add_argument('--steps',type=int,default=5000)
    parser.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    parser.add_argument('--seed',type=int,default=1)
    parser.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    return parser.parse_args()


if __name__=='__main__':
    fit(arguments())
