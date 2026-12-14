"""Refine the local encoders without changing any router, global layer or decoder."""
import argparse
import copy
import math

import torch

from arc_search import pack
from braid_loss import Windows
from connected_fit import inputs
from corridor_eval import restore
from coverage_probe import checkpoint
from optimization import optimize
from pilot import OUT,save_state
from ramp_safe import apply_chart
from report import table
from scale_data import training
from step_eval import arguments
from verify import encode


MODES = ('refine','random','norm','side','observed')


def branch(net,h,k):
    z = apply_chart(net,'encoder',h,k)
    return net.autoencoder.decode(apply_chart(net,'decoder',z,k))


@torch.no_grad()
def anchors(net,obs):
    h = encode(net,obs)
    s = net.moe.gate(h)
    i,k = torch.where(s.amax(1,keepdim=True)-s<.5)
    y = torch.cat([branch(net,h[a],b) for a,b in zip(i.split(512),k.split(512))])
    return h[i],k,y,obs[i]


def fit(net,x,ts,unit,pool,extra,mode,cfg):
    torch.manual_seed(cfg.seed)
    net.requires_grad_(False)
    teacher = copy.deepcopy(net)
    h,k,y,target = pool
    b = cfg.batch
    rate = .00005
    params = [w for e in net.moe.experts for w in e.encoder.requires_grad_(True).parameters()]
    opt = torch.optim.Adam([dict(params=params,lr=x.new_tensor(rate))],capturable=x.is_cuda,fused=True)
    extra.setup(mode)

    def mse(a,b):
        return (a-b).square().sum(1).mean()*unit**2

    def step():
        opt.zero_grad(set_to_none=True)
        # Same draws in every arm. Distillation is per expert, before gate averaging.
        idx = torch.randint(len(h),(b,),device=x.device)
        j = torch.randint(len(x),(b,),device=x.device)
        t = ts+(.99-ts)*torch.rand((b,1),device=x.device)
        noisy = net.autoencoder.encode(t*x[j]+(1.-t)*torch.randn_like(x[j]),t)
        g = net.moe.gate(noisy).softmax(1)
        pick = (g.cumsum(1)<torch.rand_like(t)).sum(1).clamp_max(g.size(1)-1)
        old = branch(teacher,noisy,pick)
        a,v = branch(net,torch.cat([h[idx],noisy]),torch.cat([k[idx],pick])).chunk(2)
        rec,drift,distill = mse(a,target[idx]),mse(a,y[idx]),mse(v,old)
        order = extra(net) if mode!='refine' else rec.new_zeros(())
        loss = .25*rec+drift+distill+cfg.strength**2*order
        loss.backward()
        opt.step()
        return torch.stack([rec,drift,distill,order]).detach()

    optimize(step,opt,[rate],cfg.steps,mode,every=1000,floor=.01)


def run(cfg,builder=Windows):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    base,_,x,scale,ts,_ = inputs(cfg)
    model = restore(cfg,base,'band')
    state = checkpoint(OUT/cfg.models/'band'/f'{cfg.name}.pth')
    raw = checkpoint(OUT/cfg.bank/'windows.pth')
    if (raw['name'],raw['start'],raw['models'])!=(cfg.name,cfg.start,cfg.models):
        raise ValueError('Window bank mismatch.')
    runs = [p.to(x.device,torch.double) for p in training(cfg,x,tracks_only=True)]
    obs,_,data = pack(runs)
    unit = scale/math.sqrt(x.size(1))
    extra = builder(model,data,raw['bank'],unit,cfg)
    pool = anchors(model,obs.to(x))
    rows = [dict(tag='band',**v) for v in extra.score(model)]
    for mode in cfg.modes:
        net = copy.deepcopy(model)
        fit(net,x,ts,unit,pool,extra,mode,cfg)
        for k,v in net.state_dict().items():
            if not (k.startswith('moe.experts.') and '.encoder.' in k):
                if not torch.equal(v,model.state_dict()[k]):
                    raise ArithmeticError('Change outside local encoders.')
        rows.extend(dict(tag=mode,**v) for v in extra.score(net))
        folder = dest/mode
        folder.mkdir()
        save_state(folder/f'{cfg.name}.pth',dict(state,model=net.state_dict(),
                   corridor=dict(mode=mode,start=cfg.start,models=cfg.models,
                                 seed=cfg.seed,steps=cfg.steps,batch=cfg.batch,
                                 strength=cfg.strength,bank=cfg.bank,guards=getattr(cfg,'guards',None))))
    table(dest/'windows.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--bank',required=True)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--strength',type=float,default=.015)
    p.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    run(arguments(parser=p))
