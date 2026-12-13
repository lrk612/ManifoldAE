"""Build teacher inputs only from the diffusion training pool."""
from pathlib import Path

import torch

from pilot import OUT
from patch_model import Model
from patch_run import data
from path_fit import pool
from coverage_probe import checkpoint


@torch.no_grad()
def inputs(cfg,dest):
    early,raw,info,center,scale = data(cfg)
    src = cfg.teacher or ('regularJ/'+cfg.name if cfg.seed==1 else f'repeatsJ/{cfg.name}{cfg.seed}')
    state = checkpoint(OUT/src/'denoise.pth')
    net = Model.restore(early,state).to(cfg.device).eval().requires_grad_(False)
    x,ids = pool(raw,'expand',dest)
    if ids is not None:
        x = x[ids]
    if state['name']!=cfg.name or state['seed']!=cfg.seed or len(x)!=state['n']:
        raise ValueError('Teacher does not match this training pool.')
    base = net.autoencoder
    a = torch.cat([base.coordinates(part.to(cfg.device)) for part in x.split(128)])
    if a.mean(0).abs().max()>1.e-4 or abs(float(a.square().sum(1).mean())-1)>.001:
        raise ValueError('Unexpected center or radius.')
    h = torch.cat([base.enc(b,b.new_full((len(b),1),.01/(.99*base.radius))) for b in a.split(128)])
    return net,a,h,src
