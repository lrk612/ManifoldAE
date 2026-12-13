"""Paired continuation with or without a loss on local directional derivatives."""
import argparse
import copy
from pathlib import Path

import torch
from torch.nn import functional as F

from pilot import ROOT, OUT, SYSTEMS, prepare, load, save_state, neighbors, smooth
from learn import experts
from core.model import decode_soft
from optimization import optimize
from pde_transfer import (pde, SYSTEMS as FIELDS, even, evaluate, encode,
                          SpatialMoEBottleneckNet, MoE_BottleneckNet)
from report import table


@torch.no_grad()
def frames(x,d,nn=40):
    # The field basis is fitted only on training observations. Work in the
    # original space when the input is small.
    obs = x-x.mean(0)
    axes = torch.eye(x.shape[-1],device=x.device,dtype=x.dtype) if x.shape[-1]<=128 else (
        torch.pca_lowrank(obs,q=max(32,2*d),center=False,niter=4)[2])
    coords = obs@axes
    ids = neighbors(coords,nn)
    blocks,quality,radius = [],[],[]
    for idx in ids.split(256):
        y = coords[idx]
        centered = y-y.mean(1,keepdim=True)
        _,s,v = torch.linalg.svd(centered,full_matrices=False)
        blocks.append(v[:,:d])
        quality.append((1-s[:,d]/s[:,d-1].clamp_min(1e-8)).clamp(0,1))
        radius.append(centered.square().sum(2).mean(1).sqrt())
    return axes,torch.cat(blocks),torch.cat(quality),torch.cat(radius)


def fit(net,x,ts,cfg):
    d = net.moe.experts[0].encoder[-1].out_features
    torch.manual_seed(cfg.seed)
    axes,basis,confidence,radius = frames(x,d)
    norm = (x-x.mean(0)).square().sum(1).mean()
    teacher = copy.deepcopy(net).eval().requires_grad_(False)
    net.requires_grad_(True)
    base,moe = net.autoencoder,net.moe
    with torch.no_grad():
        scores = torch.cat([moe.gate(encode(base,z)) for z in x.split(64)])
        gap = scores.amax(1,keepdim=True)-scores
        weight = (2-gap/2).clamp(0,1)
        goal = scores.softmax(1)
        seam = torch.where((gap<2.5).sum(1)>1)[0]
        if not len(seam):
            seam = torch.arange(len(x),device=x.device)
    rates = [.00025,.000075]
    groups = [dict(params=m.parameters(),lr=x.new_tensor(rate))
              for m,rate in zip((moe,base),rates)]
    opt = torch.optim.Adam(groups,fused=True,capturable=x.is_cuda)
    n = cfg.batch

    def step():
        opt.zero_grad(set_to_none=True)
        a = seam[torch.randint(len(seam),(n//2,),device=x.device)]
        i = torch.cat((a,torch.randint(len(x),(n-n//2,),device=x.device)))
        p = x[i]
        # Symmetric differences avoid prescribing a tangent-plane location as a clean target.
        q = F.normalize(torch.randn(n,1,d,device=x.device),dim=-1)
        v = torch.bmm(q,basis[i]).squeeze(1)@axes.T
        eps = (.25*radius[i]).clamp_min(.0001*norm.sqrt())[:,None]
        h = encode(base,torch.cat((p,p+eps*v,p-eps*v)))
        f,_ = experts(moe,h)
        y,plus,minus = base.decode(f.flatten(0,1)).view(3*n,-1,x.shape[-1]).chunk(3)
        df = (plus-minus)/(2*eps[:,None])
        w = weight[i]
        tangent = ((df-v[:,None]).square().sum(-1)*w*confidence[i,None].square()).sum(1).mean()
        clean = ((y-p[:,None]).square().sum(-1)*w).sum(1).mean()/norm
        score = moe.gate(h[:n])
        route = -(score.log_softmax(1)*goal[i]).sum(1).mean()
        soft = (y*score.softmax(1)[...,None]).sum(1)
        mix = (soft-p).square().sum(1).mean()/norm
        # Keep the previous denoiser on an independent draw.
        t = .01+.98*torch.rand((n,1),device=x.device)
        pt = x[torch.randint(len(x),(n,),device=x.device)]
        xt = t*pt+(1-t)*torch.randn_like(pt)
        def denoise(model):
            feat = model.autoencoder.encode(xt,t)
            h_all,_ = experts(model.moe,feat)
            probs = model.moe.gate(feat).softmax(1)
            routed = decode_soft(model.autoencoder.decode,h_all,probs)
            return torch.where(t>=ts,routed,model.autoencoder.decode(feat))
        noise = ((denoise(net)-denoise(teacher))/(1-t)).square().sum(1).mean()/norm
        loss = clean+.5*mix+.004*route+.0001*noise+cfg.tangent*tangent
        loss.backward()
        opt.step()
        return torch.stack((clean,mix,tangent,noise)).detach()

    optimize(step,opt,rates,cfg.steps,'tangent',every=500,floor=.01)


def read(path):
    return torch.load(path,map_location='cpu',weights_only=True)


def run(name,cfg):
    field = name in FIELDS
    folder = OUT/'pde_transfer'/cfg.tag if field else OUT/cfg.tag
    folder.mkdir(parents=True,exist_ok=True)
    dest = folder/(f'{name}_refined.pth' if field else f'{name}.pth')
    if dest.exists():
        raise FileExistsError(dest)
    if field:
        pde.RAW = cfg.source/'data/raw'
        raw = pde.load_data(name)
        x = raw.pop('diffusion_train').to(cfg.device)
        center = x.mean(0)
        std = (x-center).square().mean().sqrt()
        x = (x-center)/std
        ck = read(OUT/'pde_transfer'/cfg.init/f'{name}_refined.pth')
        ts = ck['ts']
        d = FIELDS[name][0]
        k = ck['args'].get('factor',2)*d
        if name=='ks':
            net = MoE_BottleneckNet(x.shape[1],64,intrinsic_dim=d,n_experts=k)
        else:
            net = SpatialMoEBottleneckNet(raw['field_shape'],64,d,k)
        net.load_state_dict(ck['model'])
        smooth(net.autoencoder,ck['args']['beta'])
        smooth(net.moe,ck['args']['local_beta'])
        net = net.eval().to(cfg.device)
    else:
        ck = read(OUT/cfg.init/f'{name}.pth')
        seed = ck.get('data_seed',1)
        _,x,_,ts,_ = prepare(name,seed)
        x = x.to(cfg.device)
        net = load(name,cfg.init,cfg.device)
    fit(net,x,ts,cfg)
    ck['model'] = net.state_dict()
    ck['tangent_fit'] = dict(init=cfg.init,steps=cfg.steps,seed=cfg.seed,batch=cfg.batch,
                             tangent=cfg.tangent)
    save_state(dest,ck)
    if field:
        tracks = (raw['test'].to(cfg.device)-center)/std
        ref = raw['evaluation_scale']
        if name in ('lo','ks'):
            train = even(raw['train'].flatten(0,1),2048).to(cfg.device)
            ref = (train-train.mean(0)).square().mean().sqrt()
        rows = evaluate(name,cfg.tag,net,tracks,float(std/ref.to(cfg.device)),ts,False)
        table(folder/f'{name}_reconstruction.csv',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('init')
    p.add_argument('names',nargs='+',choices=[*SYSTEMS,*FIELDS])
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--device',default='cuda')
    p.add_argument('--tangent',type=float,default=.01)
    cfg=p.parse_args()
    torch.set_num_threads(1)
    for name in cfg.names:
        run(name,cfg)
