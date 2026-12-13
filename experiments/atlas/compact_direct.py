"""Fit the compact atlas on a shuffled cloud, without any teacher checkpoint."""
import argparse
from pathlib import Path

import torch
from torch import nn

from pilot import OUT,ROOT
from compact_model import compact,fit_fourier
from learn import experts
from optimization import optimize
from patch_basis import geometry
from patch_run import data
from patch_train import train
from path_fit import pool
from poly_encoder import fit_encoder
from report import table


class Conditioned(nn.Module):
    """A time correction to shared features that vanishes at the clean endpoint."""
    def __init__(self,enc,radius):
        super().__init__()
        self.enc,self.radius = enc,float(radius)
        self.delta = nn.Sequential(nn.Linear(65,128),nn.SiLU(),nn.Linear(128,64))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self,x,sigma):
        h = self.enc(x,sigma)
        # Account for roundoff in (1-t)/t at t=.99, including zero channels.
        a = (.01/.99)**2
        u = ((sigma*self.radius).square()-a)/(.25**2-a)
        u = torch.where(u<=16*torch.finfo(sigma.dtype).eps,0.,u)
        change = self.delta(torch.cat((h,u),1).to(self.delta[0].weight))
        return h+.05*u*change.to(h)


def calibrate(enc,moe,dec,x,radius,steps):
    """Train only the new time-dependent term by per-expert diffusion loss."""
    enc = Conditioned(enc,radius).to(x.device)
    lr = .001
    opt = torch.optim.Adam(enc.delta.parameters(),lr=x.new_tensor(lr,dtype=torch.float32),
                           fused=True,capturable=x.is_cuda)
    moe.requires_grad_(False)
    def step():
        opt.zero_grad(set_to_none=True)
        target = x[torch.randint(len(x),(64,),device=x.device)]
        t = .8+.19*torch.rand_like(target[:,:1])
        sigma = (1-t)/(t*radius)
        h = enc(target+sigma*torch.randn_like(target),sigma).float()
        g = moe.gate(h).softmax(1)
        f = experts(moe,h)[0]
        pred = dec(f.flatten(0,1)).unflatten(0,g.shape)
        # The orthogonal component of v-loss has no gradient w.r.t. delta.
        err = (pred-target[:,None]).square().sum(2)
        loss = ((g*err).sum(1)/(1-t[:,0]).square()).mean()
        loss.backward()
        opt.step()
        return loss.detach()[None]
    optimize(step,opt,[lr],steps,'condition',floor=.01,every=500)
    return enc.delta.cpu().state_dict()


def restore(early,state,conditioned=True):
    net = compact(early,state)
    if conditioned:
        base = net.autoencoder
        base.enc = Conditioned(base.enc,state['radius'])
        base.enc.delta.load_state_dict(state['delta'])
    return net.eval().requires_grad_(False)


def fit(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    _,raw,*_ = data(cfg)
    x,ids = pool(raw,'expand',dest)
    x = (x if ids is None else x[ids]).to(cfg.device)
    q = x.mean(0)
    radius = float((x-q).square().sum(1).mean().sqrt())
    torch.manual_seed(1)
    axes = (torch.eye(64,device=x.device) if x.shape[1]==64 else
            torch.pca_lowrank(x-q,q=64,center=False,niter=4)[2])
    x = (x.double()-q.double())@axes.double()/radius
    torch.manual_seed(cfg.seed)
    h,targets = geometry(x,ids is not None,cfg.seed)
    enc = fit_encoder(x,h,ids is not None,cfg.patches)
    a = torch.cat([enc(b,b.new_full((len(b),1),.01/(.99*radius))) for b in x.split(128)]).float()
    moe = train(a,targets,cfg.steps)
    with torch.no_grad():
        logits = moe.gate(a)
        mask = logits.amax(1,keepdim=True)-logits<6.
        f,z = experts(moe,a)
        y = x[:,None,:].expand_as(f)[mask]
        dec,records = fit_fourier(f[mask],y,z[mask],mask.nonzero()[:,1],cfg.seed)
    table(dest/'frequency.csv',records)
    delta = calibrate(enc,moe,dec,x,radius,cfg.noise)
    state = dict(name=cfg.name,seed=cfg.seed,radius=radius,start=.8,chain=ids is not None,
                 n=len(x),q=q.cpu(),axes=axes.cpu(),steps=cfg.steps,noise=cfg.noise,delta=delta,
                 poly=enc.cpu().state_dict(),fourier=dec.cpu().state_dict(),moe=moe.cpu().state_dict())
    torch.save(state,dest/'compact.pth')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('circle','lo','cylinder'))
    p.add_argument('tag')
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--patches',type=int,default=256)
    p.add_argument('--steps',type=int,default=4000)
    p.add_argument('--noise',type=int,default=1500)
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    fit(p.parse_args())
