"""Refit the local inverses while keeping the learned charts strictly fixed."""
import argparse
import copy
import math

import torch

from arc_search import pack
from connected_fit import inputs
from corridor_eval import restore
from coverage_probe import checkpoint
from hinge_fit import source
from hinge_room import loss
from pact_decode import fit,training_ties
from pilot import OUT,save_state
from ramp_band import pairs
from ramp_safe import Extra
from report import table
from scale_data import training
from step_eval import arguments
from verify import encode


PARENTS = ('refine','inverse','split','double')


def parameters(p):
    p.add_argument('--control',required=True)
    p.add_argument('--inverse',required=True)
    p.add_argument('--combined',required=True)
    p.add_argument('--parents',nargs='+',choices=PARENTS,default=PARENTS)
    return p


def path(cfg,parent):
    return dict(refine=cfg.control,inverse=cfg.inverse,split=cfg.combined,double=cfg.combined)[parent]


def get(cfg,base,parent):
    ref = copy.copy(cfg)
    ref.models = path(cfg,parent)
    return restore(ref,base,parent)


def frozen(parent,net):
    old = parent.state_dict()
    new = net.state_dict()
    if (old.keys()!=new.keys() or type(parent.moe.gate)!=type(net.moe.gate) or
            getattr(parent.moe.gate,'scale',None)!=getattr(net.moe.gate,'scale',None)):
        raise ValueError('Model structure or gate changed.')
    free = {f'moe.experts.{i}.decoder.{k}' for i,e in enumerate(parent.moe.experts)
            for k,_ in e.decoder.named_parameters()}
    for key,v in new.items():
        if (v.dtype!=old[key].dtype or v.shape!=old[key].shape or
                (key not in free and not torch.equal(v,old[key]))):
            raise ValueError('Changed a frozen tensor at '+key)
    if not free or not all(torch.isfinite(new[k]).all() for k in free):
        raise ValueError('Missing or invalid decoder weights.')


class Inverse:
    @torch.no_grad()
    def __init__(self,net,obs,p,pair,unit,cfg,arm):
        self.net = net
        self.cycle = Extra(net,p,pair,unit,'cycle')
        self.step = pair.new_zeros(1)
        self.guard = arm in ('guard','both')
        if self.guard:
            h = encode(net,obs)
            i,keys = pairs(net.moe.gate(h))
            self.frame = source(net,h[i],keys,cfg)

    def __call__(self,h,y,target,j):
        value = self.cycle(h,y,target,j)
        if self.guard:
            value = value+.02**2*loss(self.net,self.frame,self.step,.5)
        self.step.add_(1)
        return value


def run(cfg,build=None):
    if cfg.batch%2 or cfg.batch<2 or len(set(cfg.parents))!=len(cfg.parents):
        raise ValueError('Use an even batch and distinct parents.')
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    base,_,x,scale,ts,_ = inputs(cfg)
    obs,_,data = pack([t.to(x.device,torch.double) for t in training(cfg,x,tracks_only=True)])
    obs = obs.to(x)
    unit = scale/math.sqrt(x.size(1))
    extension = build(cfg,base,x,unit,ts) if build else None
    print('MoE start',ts,flush=True)
    rows = []
    for parent in cfg.parents:
        origin = get(cfg,base,parent).requires_grad_(False)
        state = checkpoint(OUT/path(cfg,parent)/parent/f'{cfg.name}.pth')
        p,v,pair,stats = training_ties(copy.deepcopy(origin).double(),data)
        rows.append(dict(parent=parent,**stats))
        for arm in cfg.arms:
            key = parent+'_'+arm
            print(key,stats,flush=True)
            net = copy.deepcopy(origin)
            extra = Inverse(net,obs,p.to(x),pair,unit,cfg,arm)
            if extension:
                extra = extension.wrap(net,arm,extra)
            fit(net,x,obs,p.to(x),v.to(x),pair,unit,ts,True,cfg,extra=extra)
            frozen(origin,net)
            folder = dest/key
            folder.mkdir()
            save_state(folder/f'{cfg.name}.pth',dict(state,model=net.state_dict(),
                       corridor=dict(start=cfg.start,mode=key,models=path(cfg,parent),
                                     parent=parent,seed=cfg.seed,steps=cfg.steps,batch=cfg.batch,
                                     control=cfg.control)))
            ref = copy.copy(cfg)
            ref.models = cfg.tag
            reloaded = restore(ref,base,key)
            frozen(origin,reloaded)
            if any(not torch.equal(w,reloaded.state_dict()[k]) for k,w in net.state_dict().items()):
                raise ValueError('Saved model differs from trained model.')
            if extension:
                extension.measure(key,reloaded)
    table(dest/'ties.csv',rows)


def settings(arms,*,comparison=False):
    p = parameters(argparse.ArgumentParser(description=__doc__))
    if comparison:
        p.add_argument('--models',required=True)
    p.add_argument('--arms',nargs='+',default=arms,choices=arms)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--batch',type=int,default=128)
    return arguments(parser=p)


if __name__=='__main__':
    run(settings(('plain','guard')))
