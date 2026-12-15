"""Compare forward-corruption and sampler-state distillation at fixed update cost."""
import argparse
import copy

import torch

from braid_fit import branch,run
from connected_fit import inputs
from corridor_eval import restore
from core.phase2 import sampling_prediction
from hinge_fit import Hinge
from pilot import OUT
from report import table
from step_eval import arguments


MODES = ('forward','roll','forward_v','roll_v')


def weights(t,velocity):
    if not velocity:
        return torch.ones_like(t)
    w = (1.-t).square().reciprocal()
    return w/w.mean()


def draw_key(probs,u):
    """Each soft example trains one expert drawn from the unmodified router."""
    return (probs.cumsum(1)<=u).sum(1).clamp_max(probs.size(1)-1)


@torch.no_grad()
def make_pool(net,x,ts,seed,field,n=512):
    g = torch.Generator(device=x.device).manual_seed(seed)
    noise = torch.randn((n,x.size(1)),device=x.device,generator=g)
    truth = x[torch.randint(len(x),(n,),device=x.device,generator=g)]
    times = torch.linspace(.01,.99,100,device=x.device)
    dt = times[1]-times[0]
    groups = {'forward':[],'roll':[]}
    # Use exactly the arithmetic of each sampler. Inputs precede the Euler update.
    for hard in (False,True):
        state = noise.clone()
        for time in times:
            t = time.expand(n,1)
            pred = sampling_prediction(net,state,t,ts,hard)[0]
            if float(time)>=ts:
                u = torch.rand((n,1),device=x.device,generator=g)
                for key,z in [('forward',t*truth+(1-t)*noise),('roll',state)]:
                    h = net.autoencoder.encode(z,t)
                    prob = net.moe.gate(h).softmax(1)
                    k = prob.argmax(1) if hard else draw_key(prob,u)
                    target = branch(net,h,k)
                    groups[key].append((h,k,target,t[:,0]))
            delta = pred-state
            state = state+(delta*(dt/(1.-time)) if field else delta/(1.-t)*dt)
    return {k:tuple(map(torch.cat,zip(*blocks))) for k,blocks in groups.items()}


@torch.no_grad()
def audit(net,pool,unit):
    rows = []
    for source,(h,k,y,t) in pool.items():
        half = len(t)//2
        pred = torch.cat([branch(net,u,j) for u,j in zip(h.split(512),k.split(512))])
        err = (pred-y).square().sum(1)*unit**2
        for hard,ix in enumerate((slice(0,half),slice(half,None))):
            rows.append(dict(source=source,hard=hard,n=half,
                             mse=float(err[ix].mean()),velocity=float((err[ix]/(1.-t[ix]).square()).mean()),
                             tail=float(err[ix][t[ix]==t.max()].mean())))
    return rows


class Replay(Hinge):
    @torch.no_grad()
    def __init__(self,net,data,bank,unit,cfg):
        super().__init__(net,data,bank,unit,cfg)
        _,_,x,_,ts,_ = inputs(cfg)
        self.pool = make_pool(net,x,ts,30231,cfg.name=='ks')
        self.probe = make_pool(net,x,ts,30232,cfg.name=='ks',n=128)
        self.draw_more = torch.randint(len(self.pool['roll'][0]),(cfg.steps+8,cfg.batch),
                                      generator=torch.Generator().manual_seed(cfg.seed+1121)).to(x.device)
        self.dest = OUT/cfg.tag/'replay.csv'
        ref = copy.copy(cfg)
        ref.models = cfg.comparator
        shared = restore(ref,net,'shared')
        self.arms = [dict(tag='shared',**r) for r in audit(shared,self.probe,unit)]
        self.tag = 'band'

    def setup(self,mode):
        super().setup('shared')
        self.tag = mode
        self.bank = self.pool[mode.split('_')[0]]
        self.w = weights(self.bank[-1],mode.endswith('_v'))

    def __call__(self,net):
        i = self.draw_more.index_select(0,self.step)[0]
        h,k,teacher,_ = self.bank
        current = branch(net,h[i],k[i])
        error = (current-teacher[i]).square().sum(1)
        extra = 16.*self.unit**2*(error*self.w[i]).mean()
        return super().__call__(net)+extra/self.strength**2

    @torch.no_grad()
    def score(self,net):
        self.arms.extend(dict(tag=self.tag,**r) for r in audit(net,self.probe,self.unit))
        table(self.dest,self.arms)
        return super().score(net)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--bank',required=True)
    p.add_argument('--comparator',required=True)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--strength',type=float,default=.015)
    p.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    run(arguments(parser=p),Replay)
