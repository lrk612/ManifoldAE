"""Concentrate training on pairs with small reconstructed clearance."""
import argparse

import torch

from arc_search import pack
from separator_budget import distances
from separator_fit import run
from separator_geom import axis,candidates,gap,observe
from separator_loss import Separation,relative
from separator_rank import contains,keys,mine
from separator_scope import extend
from step_eval import arguments


def half_edges(y,index):
    """Take the two selected linear pieces without differentiating the discrete choice."""
    offsets = torch.stack([index//2,index%2],1)
    a = offsets.unsqueeze(2).unsqueeze(3)
    idx = torch.cat([a,a+1],2).expand(-1,-1,-1,y.size(3))
    return y.gather(2,idx)


@torch.no_grad()
def prepare(model,x,runs,unit):
    packed = pack(runs)
    observed = extend(model,packed,runs,unit,observe(packed,runs,unit))
    pair,k,n,d,h = candidates(model,observed)
    roots = mine(model,x,packed,unit)
    keep = ~contains(roots['all'],keys(k,packed[1][pair],len(packed[0])))
    pair,k,n,d = (v[keep] for v in (pair,k,n,d))
    q = d.new_empty(len(k))
    selected = torch.empty_like(k)
    for j,m in enumerate(model.moe.experts):
        for i in torch.where(k==j)[0].split(2048):
            if len(i):
                ab = pair[i]
                v = observed[0][ab]
                y = model.autoencoder.decode(m(h[ab].flatten(0,2))[0]).view_as(v)
                which,cost,span = distances(v,y,witness=True)
                direction,_ = axis(half_edges(y,which))
                if (span<=0).any():
                    raise ArithmeticError('No separation.')
                q[i] = cost/span
                selected[i],d[i] = which,span
                n[i] = torch.where((cost>1.e-10/unit)[:,None],direction,n[i])
    if not torch.isfinite(q).all():
        raise ArithmeticError('Non-finite contact ratio.')
    risk = q.argsort(stable=True)[:len(k)//100]
    print('low clearance',len(risk),float(q[risk[-1]]),flush=True)
    return observed[0].float(),h.float(),pair,k,n.float(),d.float(),selected,risk


class Contact(Separation):
    def __init__(self,bank,mode,unit,cfg):
        super().__init__(bank,'secant' if mode=='wide' else 'focus',unit,cfg)
        self.mode = mode
        self.which = self.dh

    def __call__(self,net):
        i,x,h,y = self.draw(net)
        rec = (y-x).square().sum(-1).mean()*self.unit**2
        penalty = relative(y,x)
        if self.mode=='protect':
            # Protect the weakest two pieces along the original decoder's axis.
            opening = gap(half_edges(y,self.which[i]),self.n[i])/self.d[i]
            penalty = penalty+2*((1.+(.25-opening).relu().square()).sqrt()-1.).mean()
        return rec+.05**2*penalty


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.set_defaults(init='grow',steps=5000,batch=128,seed=1,policies=['wide','rare','protect'])
    run(arguments(parser=p),prepare,Contact)
