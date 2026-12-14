"""Promote an accurate receiver and suppress its donor with a bounded score difference."""
import argparse
import copy
import math

import torch
from torch import nn

from arc_access import alternatives,conflicts,feasibility
from arc_gate import basis,features,margin,risk,variation
from arc_search import tracks
from pilot import OUT
from receiver_eval import config,setup
from receiver_fit import signature
from receiver_project import load
from receiver_sites import archive
from report import table


class Offer(nn.Module):
    """All score increments lie in [-4,4]. The common search buffer covers their span."""
    def __init__(self,gate,centers,width,coef):
        super().__init__()
        self.original = gate
        for name,v in [('centers',centers),('width',width),('coef',coef)]:
            self.register_buffer(name,v)

    def forward(self,h):
        raw = self.original(h)
        if not len(self.centers):
            return raw
        d = self.centers.size(1)
        t = h[:,-1:]
        phi = features(h[:,-d-1:-1],self.centers,self.width)
        v = self.width.square().median()/d
        strength = ((v+(.01/.99)**2)/(v+((1.-t)/t).square())).clamp_max(1.)
        return raw+4.*strength*torch.tanh(phi@self.coef)


def choose(group):
    k,p,s,e,ids,t = group
    _,_,_,price = feasibility(k,s,e)
    # Prefer a low-cost receiver with a small worst-case inverse error.
    use = price<7.98
    quality = (price/8.+e.amax(2)/.05).masked_fill(~use,torch.inf)
    best = quality.flatten(1).argmin(1)
    r = torch.where(use.any((1,2)))[0]
    return r,best[r]//s.size(-1),best[r]%s.size(-1)


def optimize(group,original,pts,edges,s,e,buffer,steps):
    k,p,score,err,ids,t = group
    r,side,j = choose(group)
    if not len(r):
        return (pts[:0],pts[:0,0],s[:0]),dict(targets=0,recovered=0,kernels=0)
    old_ok = feasibility(original[0],original[2],original[3])[0].any((1,2))
    # Equal total weight for conflicts that originally had no substitute when available.
    hard = ~old_ok[r]
    weight = torch.ones_like(hard,dtype=torch.float32)
    if hard.any():
        weight[hard] += min(8.,len(r)/int(hard.sum()))
    u,prior,i = p[r,side],score[r,side].float(),k[r]
    c,w,mask = basis(pts,u,i,s.size(1))
    _,inverse = torch.unique(u[:,3],dim=0,return_inverse=True)
    mask[inverse,j] = 1.
    A = mask.float()
    def kernel(a):
        return torch.cat([features(v,c,w).float() for v in a.split(1024)])
    sites,base,labels = buffer
    start = margin(base,labels).amin(1).float()
    x,F,G = kernel(pts),kernel(u.flatten(0,1)),kernel(sites)
    s,base = s.float(),base.float()
    bad = e>.05
    gap = s.amax(1,keepdim=True)-s
    order = variation(s,edges,8.)
    v = torch.zeros_like(A,requires_grad=True)
    opt = torch.optim.Adam([v],lr=.015)
    def shift(a):
        return 4.*torch.tanh(a@(v*A))
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        pred = prior+shift(F).view_as(prior)
        def at(idx):
            return pred.gather(2,idx[:,None,None].expand(-1,pred.size(1),1)).squeeze(2)
        low = (.52+at(i)-at(j)).relu().amax(1)
        short = (pred.amax(2)-at(j)).amax(1)
        loss = ((low.square()+short.square())*weight).sum()/weight.sum()
        delta = shift(x)
        out = s+delta
        damage = ((gap.clamp_max(.5)+out-out.amax(1,keepdim=True)).relu().square()*bad).sum()
        updated = base+shift(G).view_as(base)
        leak = margin(updated,labels).amin(1)-start.clamp_min(-.05)
        loss = loss+(20.*damage+.02*delta.square().sum())/len(x)
        loss = loss+(4.*(leak.relu().square()*(start<=0)).sum()+.25*order(delta))/len(r)
        loss = loss+.001*(v*A).square().sum()/len(c)
        loss.backward()
        opt.step()
    coef = (v.detach()*A).to(c)
    if not torch.isfinite(coef).all():
        raise ArithmeticError('Invalid signed update.')
    return (c,w,coef),dict(targets=len(r),recovered=int(hard.sum()),kernels=len(c))


SOURCES = dict(signed='base',teach='target',safe='union')


def restore(cfg,bank,x):
    state = torch.load(OUT/cfg.offer/'offers.pth',map_location='cpu',weights_only=True)
    for tag,name in SOURCES.items():
        net = copy.deepcopy(bank[name])
        if state['signatures'][tag]!=signature(net,x):
            raise ValueError('Receiver weights do not match routing experiment.')
        params = [a.to(x.device) for a in state['coefficients'][tag]]
        net.moe.gate = Offer(bank['base'].moe.gate,*params)
        bank[tag] = net.eval()
    return bank


def train(cfg):
    if not cfg.train:
        raise ValueError('Training trajectories only.')
    folder,bank,x,scale,_,ds = setup(cfg)
    unit = scale/math.sqrt(x.size(1))
    load(cfg,x,bank)
    base = bank['base']
    (_,v), = tracks(cfg,x,ds)
    packed,cache = archive(base,v,cfg.search,'train')
    pts,edges,_ = packed
    original = conflicts(base,packed,cache,unit)
    buffer = risk(base,packed,cache)
    log,params,digests = [],{},{}
    for tag,name in SOURCES.items():
        model = copy.deepcopy(bank[name])
        digests[tag] = signature(model,x)
        model.moe.gate = base.moe.gate
        group = conflicts(model,packed,cache,unit)
        if any(not torch.equal(group[i],original[i]) for i in (0,2,4,5)):
            raise ValueError('Conflict labels or original scores changed.')
        s,e = alternatives(model,pts[:,None],unit)
        values,record = optimize(group,original,pts,edges,s[:,0],e[:,0],buffer,cfg.steps)
        params[tag] = tuple(v.cpu() for v in values)
        log.append(dict(tag=tag,**record))
        print(log[-1],flush=True)
    torch.save(dict(signatures=digests,coefficients=params),folder/'offers.pth')
    table(folder/'offers.csv',log)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--projection',required=True)
    p.add_argument('--search',required=True)
    p.add_argument('--steps',type=int,default=200)
    train(config(p))
