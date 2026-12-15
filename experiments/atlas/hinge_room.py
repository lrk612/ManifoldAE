"""Retain a fixed fraction of each observation's original shared gate margin."""
import argparse

from braid_fit import branch,run
from braid_project import Advice
from hinge_fit import Hinge
from ramp_band import deficits
from step_eval import arguments
from verify import encode


MODES = ('room','equal','split','double')


def bound(initial,alpha):
    # For initial < .5, keeping any positive fraction gives a strict interior point.
    if not 0.<alpha<=1.:
        raise ValueError('The retained fraction must be in (0,1].')
    return .5-alpha*(.5-initial)


def loss(net,group,step,alpha):
    h,keys,_,_,tape = group
    i = tape.index_select(0,step)[0]
    pair = keys[i]
    y = branch(net,h[i],pair[:,0])
    scores = net.moe.gate(encode(net,y))
    after = deficits(scores,pair).amax(1)
    if alpha is None:
        return (after-.25).relu().mean()
    before = deficits(net.moe.gate(h[i]),pair).amax(1).detach()
    return (after-bound(before,alpha)).relu().mean()


def protect(net,frames,ties,step,tag):
    if tag not in MODES:
        raise ValueError('Unknown margin constraint.')
    value = loss(net,frames,step,1. if tag=='equal' else .5)
    if tag in ('split','double'):
        value = value+loss(net,ties,step,None)
        if tag=='split':
            value = .5*value
    return .02**2*value


class Interior(Hinge):
    def __call__(self,net):
        extra = protect(net,self.frames,self.crossing,self.step,self.guard)
        return Advice.__call__(self,net)+extra/self.strength**2


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--bank',required=True)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--strength',type=float,default=.015)
    p.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    run(arguments(parser=p),Interior)
