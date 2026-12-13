"""Distill both shared maps from one frozen teacher, with no test frames."""
import argparse
from pathlib import Path

import torch

from pilot import OUT,ROOT
from compact_inputs import inputs
from compact_model import DenseEncoder,DenseDecoder,fit_fourier
from coverage_probe import checkpoint
from learn import experts
from optimization import optimize
from poly_encoder import fit_encoder
from report import table


def fit_dense(x,h,moe,f,y,radius,steps):
    eig,axes = torch.linalg.eigh(x.T@x/len(x))
    variance = eig.clamp_min(0)+.02**2*eig[-1]
    enc = DenseEncoder(axes.float(),variance.float()).to(x.device)
    dec = DenseDecoder().to(x.device)
    x,h,f,y = [v.float() for v in (x,h,f,y)]
    lr = .001
    params = list(enc.parameters())+list(dec.parameters())
    opt = torch.optim.Adam(params,lr=x.new_tensor(lr),fused=True,capturable=x.is_cuda)
    with torch.no_grad():
        code = experts(moe,h)[1]
        g = moe.gate(h)
        w = (g.amax(1,keepdim=True)-g<6.).float()
    clean = x.new_full((128,1),.01/(.99*radius))

    def step():
        opt.zero_grad(set_to_none=True)
        i = torch.randint(len(x),(128,),device=x.device)
        j = torch.randint(len(f),(128,),device=x.device)
        # Independent losses let us swap either map into the reference.
        t = .8+.19*torch.rand_like(clean)
        sigma = (1-t)/(t*radius)
        a = enc(x[i],clean)
        b = enc(x[i]+sigma*torch.randn_like(x[i]),sigma)
        recon = (dec(f[j])-y[j]).square().sum(1).mean()
        field = (a-h[i]).square().mean()
        z = experts(moe,a)[1]
        position = ((z-code[i]).square().squeeze(2)*w[i]).sum(1).mean()
        noisy = (b-h[i]).square().mean()
        (field+.2*position+.02*noisy+recon).backward()
        opt.step()
        return torch.stack((field,position,noisy,recon)).detach()
    optimize(step,opt,[lr],steps,'dense',floor=.003,every=2000)
    return enc.eval(),dec.eval()


def fit(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    teacher,x,h,src = inputs(cfg,dest)
    meta = checkpoint(OUT/src/'denoise.pth')
    base = teacher.autoencoder
    torch.manual_seed(cfg.seed)
    with torch.no_grad():
        logits = teacher.moe.gate(h.float())
        mask = logits.amax(1,keepdim=True)-logits<6.
        f,z = experts(teacher.moe,h.float())
        y = x[:,None,:].expand_as(f)[mask]
        f,z = f[mask],z[mask]
    poly = fit_encoder(x,h,bool(meta['chain']),cfg.patches)
    fourier,records = fit_fourier(f,y,z,mask.nonzero()[:,1],cfg.seed)
    table(dest/'frequency.csv',records)
    print(src,len(x),len(f),records,flush=True)
    state = dict(name=cfg.name,seed=cfg.seed,src=src,radius=base.radius,start=meta['start'],
                 q=base.q.float().cpu(),axes=base.axes.float().cpu(),steps=cfg.steps,
                 poly=poly.cpu().state_dict(),fourier=fourier.cpu().state_dict())
    if cfg.steps:
        enc,dec = fit_dense(x,h,teacher.moe,f,y,base.radius,cfg.steps)
        state.update(mlp_e=enc.cpu().state_dict(),mlp_d=dec.cpu().state_dict())
    state['moe'] = teacher.moe.cpu().state_dict()
    torch.save(state,dest/'compact.pth')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('circle','lo','cylinder'))
    p.add_argument('tag')
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--patches',type=int,default=256)
    p.add_argument('--steps',type=int,default=18000)
    p.add_argument('--teacher')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    fit(p.parse_args())
