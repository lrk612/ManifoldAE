"""Do losses improve their own geometric targets on unseen trajectories?"""
import argparse
import math

import torch

from arc_search import pack
from connected_fit import inputs
from corridor_eval import restore
from pilot import OUT
from readout_eval import splits
from report import table
from scale_data import training
from separator_geom import candidates,observe
from separator_loss import MODES
from separator_rank import METRICS,contains,keys,mine,readings
from step_eval import arguments


@torch.no_grad()
def panel(net,x,runs,unit):
    """A common random panel, drawn before examining any treatment."""
    packed = pack(runs)
    previous = mine(net,x,packed,unit)
    obs = observe(packed,runs,unit)
    pair,k,n,d,h = candidates(net,obs)
    key = keys(k,packed[1][pair],len(packed[0]))
    ids = torch.where(~contains(previous['all'],key))[0]
    if len(ids)<10:
        raise ValueError('Not enough eligible pairs.')
    rng = torch.Generator().manual_seed(501)
    i = ids[torch.randperm(len(ids),generator=rng)[:20000].to(ids.device)]
    return len(ids),(obs[0],h,pair[i],k[i],n[i],d[i])


@torch.no_grad()
def measure(net,bank):
    samples,h,pair,k,n,d = bank
    q = d.new_empty((len(k),len(METRICS)))
    for j,m in enumerate(net.moe.experts):
        for i in torch.where(k==j)[0].split(2048):
            if len(i):
                ab = pair[i]
                q[i] = readings(net,m,samples[ab],h[ab],n[i],d[i])
    if not torch.isfinite(q).all():
        raise ArithmeticError('Nonfinite readout.')
    return q[:,-2:]


def describe(q):
    response,order = q.unbind(1)
    return dict(n=len(q),strength=float(response.mean()),low=int((response<.25).sum()),
                deficit=float((.25-response).relu().square().mean()),order=float(order.median()),
                lost=int((order<=0).sum()),small=int((order<.25).sum()))


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    base,_,x,scale,_,ds = inputs(cfg)
    early = restore(cfg,base,cfg.init).double()
    cfg.models = cfg.fitted
    models = {m:restore(cfg,base,cfg.init+'_'+m).double() for m in MODES}
    for model in models.values():
        for key,v in early.state_dict().items():
            if key.startswith(('autoencoder.encoder.','moe.gate.')) and not torch.equal(model.state_dict()[key],v):
                raise ArithmeticError('Unexpected backbone change.')
    unit = scale/math.sqrt(x.size(1))
    paths = [('train',[p.to(x.device,torch.float64) for p in training(cfg,x,tracks_only=True)])]
    paths.extend((s,[p.double()]) for s,p in splits(cfg,ds) if s not in ('standard','val_bursts'))
    results = []
    for split,runs in paths:
        size,bank = panel(early,x.double(),runs,unit)
        before = measure(early,bank)
        risk = before[:,0].argsort(stable=True)[:len(before)//10]
        for mode,model in [('initial',early),*models.items()]:
            q = before if mode=='initial' else measure(model,bank)
            for subset,val in [('random',q),('weak',q[risk])]:
                results.append(dict(split=split,init=cfg.init,mode=mode,subset=subset,
                                    pool=size,**describe(val)))
        print(split,size,flush=True)
    table(dest/'response.csv',results)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init',choices=('grow','across'),required=True)
    p.add_argument('--models',required=True)
    p.add_argument('--fitted',required=True)
    run(arguments(parser=p))
