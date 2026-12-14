"""Learn low-dimensional MoE charts on a smooth local regression of the training cloud."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from pilot import OUT,ROOT,smooth
from compact_direct import calibrate,Conditioned
from compact_model import fit_fourier,FourierDecoder
from core.model import MoE_AE
from learn import experts
from pair_eval import groups
from pair_pool import inputs
from patch_basis import geometry
from patch_model import Backbone,Model
from patch_train import train
from path_fit import pool
from report import table
import tangent_patch


COUNTS = dict(circle=2,lo=2,cylinder=2,sphere=4,torus=8,mobius=16,klein=8)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=COUNTS)
    p.add_argument('tag')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    p.add_argument('--degree',type=int,default=4)
    p.add_argument('--field',choices=('ambient','landmark'),default='landmark')
    p.add_argument('--orthogonal',action='store_true')
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--patches',type=int,default=256)
    p.add_argument('--steps',type=int,default=4000)
    p.add_argument('--noise',type=int,default=1500)
    torch.set_num_threads(1)
    return p.parse_args()


def data(cfg):
    early,x,info,d = inputs(cfg)
    return early,SimpleNamespace(raw=x,info=info,a=x,d=d,K=COUNTS[cfg.name])


def restore(early,state,calibrated=True):
    enc = tangent_patch.restore(state['enc'],state['d'],state['degree'])
    if calibrated:
        enc = Conditioned(enc,state['radius'])
        enc.delta.load_state_dict(state['delta'])
    coef = state['dec']
    dec = FourierDecoder(coef['omega'],coef['readout'])
    backbone = Backbone(early,enc,dec,state['mean'].double(),state['axes'].double(),state['radius'])
    moe = smooth(MoE_AE(64,state['d'],state['K']),6.)
    moe.load_state_dict(state['moe'])
    return Model(backbone,moe).eval().requires_grad_(False)


def fit(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    early,p = data(cfg)
    x = p.raw.cpu()
    ids = None
    # Existing masked training-only endpoint check, only defined for curves.
    if p.d==1:
        x,ids = pool(x,'expand',dest)
    x = (x if ids is None else x[ids]).to(cfg.device)
    q = x.mean(0)
    radius = float((x-q).square().sum(1).mean().sqrt())
    torch.manual_seed(1)
    axes = (torch.eye(64,device=x.device) if x.shape[1]==64 else
            torch.pca_lowrank(x-q,q=64,center=False,niter=4)[2])
    x = (x.double()-q.double())@axes.double()/radius
    torch.manual_seed(cfg.seed)
    h,targets = geometry(x,ids is not None,cfg.seed,p.d,p.K)
    enc = tangent_patch.fit_patches(x,h,p.d,cfg.degree,cfg.patches,cfg.field,cfg.orthogonal)
    a = torch.cat([enc(b,b.new_full((len(b),1),.01/(.99*radius))) for b in x.split(128)]).float()
    print('patches',len(x),float(enc.floor),float(a.std()),flush=True)
    moe = train(a,targets,cfg.steps)
    with torch.no_grad():
        logits = moe.gate(a)
        mask = logits.amax(1,keepdim=True)-logits<6.
        f,z = experts(moe,a)
        y = x[:,None,:].expand_as(f)[mask]
        dec,records = fit_fourier(f[mask],y,z[mask][:,0],mask.nonzero()[:,1],cfg.seed)
    table(dest/'frequency.csv',records)
    delta = calibrate(enc,moe,dec,x,radius,cfg.noise)
    state = dict(name=cfg.name,seed=cfg.seed,d=p.d,K=p.K,radius=radius,mean=q.cpu(),
                 axes=axes.cpu(),degree=cfg.degree,field=cfg.field,n=len(x),added=len(x)-len(p.raw),
                 steps=cfg.steps,noise=cfg.noise,enc=enc.cpu().state_dict(),dec=dec.cpu().state_dict(),
                 delta=delta,moe=moe.cpu().state_dict())
    torch.save(state,dest/'model.pth')
    # A small first check before the independent differential and sampling audit.
    with torch.no_grad():
        tests,factor = groups(cfg,p)
        net = restore(early,state,False)
        net = net.to(cfg.device)
        diff = []
        for v in tests['test'].to(p.raw).split(128):
            g = net(.99*v,v.new_full((len(v),1),.99),hard=True)[0]
            diff.append((v-g).square().mean(1))
        print('Hard test',float(torch.cat(diff).mean().sqrt()*factor),flush=True)


if __name__=='__main__':
    fit(arguments())
