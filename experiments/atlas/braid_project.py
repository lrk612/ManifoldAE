"""Ask what transverse motion the frozen decoder can account for locally."""
import argparse
import copy

import torch
from torch.nn.functional import normalize

from braid_fit import run
from braid_geom import dot,normal
from braid_loss import Windows,samples,transverse
from pilot import OUT
from ramp_safe import apply_chart
from report import table
from step_eval import arguments
from step_overlap import differential
from verify import encode


MODES = ('decoder','trust','inverse')


def projected(B,dx,W,axis):
    """Least-squares displacement in raw z, then change to row coordinates zW."""
    U,s,Vh = torch.linalg.svd(B,full_matrices=False)
    if B.ndim!=3 or B.size(1)<B.size(2) or (s[:,-1]<=1.e-9*s[:,0]).any():
        raise ValueError('Expected a full column rank decoder derivative.')
    gap = (U.mT@dx.unsqueeze(2)).squeeze(2)
    dz = (Vh.mT@(gap/s).unsqueeze(2)).squeeze(2)
    target = normal((dz[:,None]@W).squeeze(1),axis)
    explained = gap.square().sum(1)/dx.square().sum(1).clamp_min(1.e-30)
    direction = torch.linalg.solve(W.mT,axis.unsqueeze(2))
    a = normalize((B@direction).squeeze(2),dim=1)
    longitudinal = dot(normalize(dx,dim=1),a).square()
    return target,explained,(explained-longitudinal).clamp(0.,1.)


def targets(net,p,k,W,u):
    n,b,m,_ = p.shape
    h = encode(net,p.flatten(0,2))
    z = apply_chart(net,'encoder',h,k.repeat_interleave(b*m)).view(n,b,m,-1)
    chart = k.repeat_interleave(m)
    mid = z.mean(1).flatten(0,1)

    def decode(x):
        return net.autoencoder.decode(apply_chart(net,'decoder',x,chart))

    _,B = differential(decode,mid)
    v,ratio,lateral = projected(B,(p[:,1]-p[:,0]).flatten(0,1),
                               W.repeat_interleave(m,0),u.repeat_interleave(m,0))
    return v.view(n,m,-1),ratio.view(n,m),lateral.view(n,m)


def direction(v,lateral):
    # A sign reversal along the window reduces confidence even at high local fit.
    a = (normalize(v,dim=-1)*lateral.sqrt()[...,None]).mean(1)
    return normalize(a,dim=1),a.square().sum(1)


@torch.no_grad()
def decoder_bank(net,bank,key,data,unit):
    block = bank[key]
    device = data[0].device
    k,pair,t,u = [block[s].to(device) for s in ('k','pair','t','axis')]
    W = bank['transform'].to(device)[k]*unit
    results = []
    for a in range(0,len(k),128):
        i = slice(a,a+128)
        p = samples(data,pair[i],t[i])
        results.append(targets(net,p,k[i],W[i],u[i]))
    v,ratio,lateral = map(torch.cat,zip(*results))
    b,confidence = direction(v,lateral)
    metrics = dict(n=len(k),projection=float(ratio.mean()),cross=float(lateral.mean()),
                   confidence=float(confidence.mean()),median=float(confidence.median()),
                   weak=int((confidence<.01).sum()),stable=int((confidence>.5).sum()))
    return (v.float(),b.float(),confidence.float()),metrics


class Advice(Windows):
    def __init__(self,net,data,bank,unit,cfg):
        super().__init__(net,data,bank,unit,cfg)
        ref = copy.deepcopy(net).double()
        rows = []
        for key in ('latent','observed','latent_random'):
            info,metrics = decoder_bank(ref,bank,key,data,unit)
            if key=='latent':
                self.advice = info
            rows.append(dict(subset=key,**metrics))
        table(OUT/cfg.tag/'advice.csv',rows)
        print(rows,flush=True)

    def setup(self,mode):
        super().setup('side')
        self.mode = mode

    def __call__(self,net):
        i = self.draw[self.key].index_select(0,self.step)[0]
        self.step.add_(1)
        args = tuple(v[i] for v in self.pools[self.key])
        w = transverse(net,*args)
        v,b,confidence = [q[i] for q in self.advice]
        margin = args[3]
        if self.mode=='inverse':
            diff = (w-v).square().sum(2)/margin.clamp_min(.0004).square()
            return torch.log1p(diff).mean()
        deficit = (margin-dot(w,b[:,None])).relu()/margin.clamp_min(.0004)
        loss = deficit.square().mean(1)
        return (loss*confidence).mean() if self.mode=='trust' else loss.mean()


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--bank',required=True)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--strength',type=float,default=.015)
    p.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    run(arguments(parser=p),Advice)
