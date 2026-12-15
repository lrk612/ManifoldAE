"""Keep a decoded switch in both charts while correcting transverse coordinates."""
import argparse
import copy

import torch

from braid_fit import branch,run
from braid_project import Advice
from pact_decode import training_ties
from pilot import OUT
from ramp_band import deficits,pairs
from report import table
from step_eval import arguments
from verify import encode


MODES = ('inverse','distill','frames','shared','alone','reserve','buffer')


def cost(margin,old,mode):
    """Include all competitors. In reserve, preserve the safer side of the old margin."""
    if mode=='reserve':
        # Protect small deficits already achieved; try to repair old failures as well.
        return (margin-old.clamp(.10,.25)).relu().mean()
    if mode=='buffer':
        return (margin-.25).relu().mean()*4.
    if mode not in ('shared','alone','frames'):
        raise ValueError('Unknown guard.')
    return (margin-.25).relu().mean()


def deficit(net,y,keys):
    return deficits(net.moe.gate(encode(net,y)),keys).amax(1)


@torch.no_grad()
def source(net,h,keys,cfg):
    if not len(keys):
        raise ValueError('Training needs examples shared by two charts.')
    old = torch.cat([branch(net,v,k[:,0]) for v,k in zip(h.split(512),keys.split(512))])
    d = torch.cat([deficit(net,y,k) for y,k in zip(old.split(512),keys.split(512))])
    tape = torch.randint(len(h),(cfg.steps+8,cfg.batch),
                         generator=torch.Generator().manual_seed(cfg.seed+7789))
    return h,keys,old,d,tape.to(h.device)


class Hinge(Advice):
    @torch.no_grad()
    def __init__(self,net,data,bank,unit,cfg):
        super().__init__(net,data,bank,unit,cfg)
        p,_,pair,stats = training_ties(copy.deepcopy(net).double(),data)
        keys = torch.stack((pair,pair.flip(1)),1).flatten(0,1)
        self.crossing = source(net,encode(net,p.float()).repeat_interleave(2,0),keys,cfg)
        h = encode(net,data[0].float())
        idx,keys = pairs(net.moe.gate(h))
        self.frames = source(net,h[idx],keys,cfg)
        self.unit = unit
        self.strength = cfg.strength
        for name,group in [('switch',self.crossing),('frame',self.frames)]:
            stats[name] = len(group[0])
            stats[name+'_outside'] = int((group[3]>=.5).sum())
        table(OUT/cfg.tag/'support.csv',[stats])
        print(stats,flush=True)

    def setup(self,mode):
        super().setup('inverse')
        self.guard = mode

    def __call__(self,net):
        if self.guard=='inverse':
            return super().__call__(net)
        h,keys,y,old,tape = self.frames if self.guard=='frames' else self.crossing
        i = tape.index_select(0,self.step)[0]
        current = branch(net,h[i],keys[i,0])
        inv = super().__call__(net)
        if self.guard=='distill':
            extra = 8.*(current-y[i]).square().sum(1).mean()*self.unit**2
        else:
            margin = deficit(net,current,keys[i])
            extra = .02**2*cost(margin,old[i],self.guard)
        # braid_fit multiplies the returned term by strength squared.
        return (0. if self.guard=='alone' else inv)+extra/self.strength**2


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--bank',required=True)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--strength',type=float,default=.015)
    p.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    run(arguments(parser=p),Hinge)
