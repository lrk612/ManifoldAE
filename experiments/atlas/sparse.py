"""Test a bounded-slope sparse partition without changing network weights."""
import argparse
import math

import torch

from pilot import OUT, SHAPES, load, prepare
from partition import Partition, compare
from generate import score
from report import table
from core import phase2
from manifolds.run import EVAL_SEED, SAMPLES


def power(logits,margin=.5,p=1.1):
    """Scaled alpha-entmax with alpha=1+1/p. The derivative here is first-order."""
    if p<=1 or margin<=0 or not math.isfinite(p+margin) or logits.shape[-1]==0:
        raise ValueError('Use p>1, margin>0 and at least one expert.')
    # Solve sum_i (v_i - c)_+^p = 1. Subtract a common shift for numerical stability.
    v = (logits-logits.detach().amax(-1,keepdim=True))/margin
    x = v.detach()
    lo = x[...,:1].new_full(x[...,:1].shape,-1.)
    hi = torch.zeros_like(lo)
    for _ in range(54 if x.dtype==torch.float64 else 25):
        c = (lo+hi)/2
        above = (x-c).relu().pow(p).sum(-1,keepdim=True)>1
        lo,hi = torch.where(above,c,lo),torch.where(above,hi,c)
    # Implicit first derivative dc = sum_i a_i dv_i / sum_i a_i.
    a = (x-lo).relu().pow(p-1)
    c = lo+((v-x)*a).sum(-1,keepdim=True)/a.sum(-1,keepdim=True)
    w = (v-c).relu().pow(p)
    return w/w.sum(-1,keepdim=True)


class Sparse(Partition):
    weighting = staticmethod(power)


@torch.no_grad()
def run(tag,name,device):
    ds,_,truth,_,_ = prepare(name,1)
    net = load(name,tag,device).eval()
    if net.data_seed!=1 or not getattr(net,'switch_time',None):
        raise ValueError('Expected a calibrated seed-1 model.')
    rng = torch.Generator().manual_seed(EVAL_SEED)
    initial = torch.randn(SAMPLES,64,generator=rng).to(device)
    val = phase2.sample(Sparse(net),ds,num_samples=SAMPLES,steps=100,
                        t_speciation=net.switch_time,initial_noise=initial)[0]
    result = score(tag,name,'power',ds,truth.numpy(),val.cpu().numpy())
    row = list(compare(net,name,ds,128,extra=power))[-1]
    table(OUT/tag/f'power_{name}_128.csv',
          [dict(tag=tag,**row,w1=result['w1'],support_dist=result['support'])])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tags',nargs='+')
    parser.add_argument('--names',nargs='+',choices=SHAPES,default=SHAPES)
    parser.add_argument('--device',default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(1)
    for tag in args.tags:
        for name in args.names:
            run(tag,name,args.device)
