"""Fit one-dimensional graph features and denoising experts using training frames only."""
import argparse
from pathlib import Path

import torch

from pilot import OUT,ROOT,prepare
from core.model import BottleneckNet
from pde.conv_backbone import SpatialBottleneckNet
from coverage_probe import checkpoint,pde
from path_fit import pool
from patch_model import Model,Backbone
from patch_train import initialize,fine_tune
from report import table


def data(cfg):
    name = cfg.name
    if name=='circle':
        points = prepare(name,1)[1]
        center,scale = 0.,1.
        base = BottleneckNet(64)
        info = {}
    else:
        pde.RAW = cfg.source/'data/raw'
        info = pde.load_data(name)
        points = info['diffusion_train']
        base = SpatialBottleneckNet(info['field_shape'])
    root = cfg.source/'log'/name/f'x{points.shape[1]}_z64/seed1'
    if name!='circle':
        stats = checkpoint(root/'normalization.pth')
        center,scale = stats['center'],stats['scale']
    base.load_state_dict(checkpoint(root/'model.pth'))
    return base.to(cfg.device).eval(),(points-center)/scale,info,center,scale


def fit(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    early,raw,*_ = data(cfg)
    x,ids = pool(raw,'control' if cfg.plain else 'expand',dest)
    if ids is not None:
        x = x[ids]
    x = x.to(cfg.device)
    q = x.mean(0)
    radius = (x-q).square().sum(1).mean().sqrt().item()
    torch.manual_seed(1)
    axes = (torch.eye(64,device=x.device) if x.shape[1]==64 else
            torch.pca_lowrank(x-q,q=64,center=False,niter=4)[2])
    features = ((x-q).double()@axes.double())/radius
    enc,moe,dec = initialize(features,ids is not None,cfg.seed,cfg.steps,cfg.mode,cfg.stride,cfg.regular)
    net = Model(Backbone(early,enc,dec,q.double(),axes.double(),radius),moe)
    counts = dict(name=cfg.name,seed=cfg.seed,mode=cfg.mode,stride=cfg.stride,
                  raw=len(raw),n=len(x),chain=int(ids is not None),radius=radius,
                  responses=len(enc.c),readout=len(dec.centers),start=cfg.start,
                  regular=int(cfg.regular),step=enc.step,band=float(dec.band))
    def save(tag):
        state = {**net.state(),**counts}
        torch.save(state,dest/(tag+'.pth'))
        print(tag,counts,flush=True)
    save('geometry')
    fine_tune(enc,moe,dec,features,radius,cfg.noise,cfg.start)
    save('denoise')
    table(dest/'config.csv',[counts])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('circle','cylinder','lo'))
    p.add_argument('tag')
    p.add_argument('--mode',choices=('jet','point'),default='jet')
    p.add_argument('--stride',type=int,default=1)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--plain',action='store_true',help='Disable endpoint extension.')
    p.add_argument('--regular',action='store_true',help='Fit quadratic readout and wider support.')
    p.add_argument('--steps',type=int,default=4000)
    p.add_argument('--noise',type=int,default=1500)
    p.add_argument('--start',type=float,default=.8)
    p.add_argument('--device',default='cuda')
    p.add_argument('--source',type=Path,default=ROOT)
    torch.set_num_threads(1)
    fit(p.parse_args())
