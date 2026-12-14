"""Compare order repair with and without a penalty for harming other windows."""
import argparse

import torch

from braid_cover import signed
from braid_fit import run
from braid_geom import dot,flip
from braid_loss import Windows,prepare,transverse
from coverage_probe import checkpoint
from pilot import OUT
from step_eval import arguments


MODES = ('uniform','keep','joint','wide')


def safeguard(w,direction,margin,old,expand):
    score = dot(w,direction[:,None])
    target = margin if expand else torch.minimum(margin,.5*old)
    return ((target-score).relu()/margin.clamp_min(.0004)).square().mean()


def blocks(net,items):
    return torch.cat([transverse(net,*batch) for batch in zip(*(v.split(256) for v in items))])


class Guards(Windows):
    @torch.no_grad()
    def __init__(self,net,data,bank,unit,cfg):
        super().__init__(net,data,bank,unit,cfg)
        raw = checkpoint(OUT/cfg.guards/'guards.pth')
        if (raw['name'],raw['start'],raw['models'])!=(cfg.name,cfg.start,cfg.models):
            raise ValueError('Different source for the protective set.')
        self.guard = {}
        for key in ('risk','uniform'):
            info = raw['bank'][key]
            items = []
            for block in range(0,len(info['k']),512):
                q = {k:v[block:block+512] for k,v in info.items()}
                one = dict(samples=q,transform=bank['transform'])
                items.append(prepare(net,data,one,'samples',unit))
            args = tuple(map(torch.cat,zip(*items)))
            w = blocks(net,args)
            target,direction = signed(w)
            g = torch.Generator().manual_seed(cfg.seed+10111)
            tape = torch.randint(len(w),(cfg.steps+8,cfg.batch//2),generator=g).to(w.device)
            self.guard[key] = (args,target,direction,tape)
            print(key,'initial flips',int(flip(w).sum()),flush=True)

    def setup(self,mode):
        super().setup('side')
        self.mode = mode

    def __call__(self,net):
        items,before,direction,tape = self.guard['uniform' if self.mode=='uniform' else 'risk']
        i = tape.index_select(0,self.step)[0]
        loss = super().__call__(net)
        args = tuple(v[i] for v in items)
        value = safeguard(transverse(net,*args),direction[i],args[3],before[i],self.mode in ('joint','wide'))
        # Keep the same draws even when training only on previously ordered windows.
        return value if self.mode=='wide' else loss+value

    @torch.no_grad()
    def score(self,net):
        out = super().score(net)
        for key,(args,before,direction,_) in self.guard.items():
            w = blocks(net,args)
            out.append(dict(subset=key,n=len(w),flips=int(flip(w).sum()),
                            mean_gap=float(w.norm(dim=2).mean()),mean_margin=float(args[3].mean()),
                            keep=float(safeguard(w,direction,args[3],before,False)),
                            expand=float(safeguard(w,direction,args[3],before,True))))
        return out


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--bank',required=True)
    p.add_argument('--guards',required=True)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--strength',type=float,default=.015)
    p.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    run(arguments(parser=p),Guards)
