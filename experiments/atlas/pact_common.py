"""Search a common pool of roots once, then compare all frozen-coordinate gates."""
import argparse
import copy
import math

import torch

from arc_orbit import orbits,refine
from arc_search import collect,distinct,pack,positions
from connected_fit import inputs
from pact_eval import frozen
from pact_members import masks,membership
from pilot import OUT
from readout_eval import splits
from report import table
from step_eval import arguments
from verify import encode


class Union(torch.nn.Module):
    """A broad search mask only. It is never used for inference or metrics."""
    def __init__(self,gates):
        super().__init__()
        self.gates = torch.nn.ModuleList(gates)

    def forward(self,h):
        s = torch.stack([gate(h) for gate in self.gates])
        return (s-s.amax(2,keepdim=True)).amax(0)


def points(net,cache,buf,unit,orbit):
    samples,ids,data = buf
    pts,chart = [],[]
    for k,(a,t) in enumerate(cache):
        if not len(a):
            continue
        a,t = a.to(ids),t.to(samples)
        if orbit is None:
            q = positions(data,a,t)
        else:
            # Do not discard a candidate based on membership before continuous refinement.
            ok,t,p,_ = refine(net,net.moe.experts[k],orbit,ids[a],t,unit)
            keep = distinct(a[ok],t[ok])
            q = p[ok][keep].flatten(0,1)
        if len(q):
            pts.append(q)
            chart.append(ids.new_full((len(q)//2,),k))
    if not pts:
        return samples[:0],ids[:0]
    return torch.cat(pts),torch.cat(chart)


def matched(logits,error,k):
    m,g = masks(logits,error)
    active = m.gather(1,k.repeat_interleave(2)[:,None]).view(-1,2).all(1)
    good = g.any(1).view(-1,2).all(1)
    apart = ~m.view(len(k),2,-1).all(1).any(1)
    return active,good,apart


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    base,_,x,scale,_,ds = inputs(cfg)
    nets,_ = frozen(cfg,base,x)
    origin = nets['start']
    search = copy.deepcopy(origin)
    search.moe.gate = Union([m.moe.gate for m in nets.values()])
    unit = scale/math.sqrt(x.size(1))
    rows = []
    for split,path in splits(cfg,ds):
        buf = pack([path.double()])
        cache,_ = collect(search,x.double(),buf,unit,4,.5)
        orbit = orbits(ds,split,*buf[:2]) if cfg.name=='lorenz' else None
        q,k = points(origin,cache,buf,unit,orbit)
        if len(k):
            h = encode(origin,q)
            s,e = membership(origin,q,unit)
            old = matched(s,e,k)[0]
        for tag,net in nets.items():
            if len(k):
                new,good,apart = matched(net.moe.gate(h),e,k)
                lost = old&~new
                counts = [int(t.sum()) for t in (old,new,lost,lost&good,lost&good&apart,new&~old)]
            else:
                counts = [0]*6
            if counts[0]-counts[2]+counts[5]!=counts[1]:
                raise ArithmeticError('Common root mismatch.')
            row = dict(split=split,tag=tag,pool=len(k),**dict(zip(
                ('before','after','lost','usable','apart','gained'),counts)))
            rows.append(row)
            print(row,flush=True)
    table(dest/'common.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--modes',nargs='+',required=True)
    run(arguments(parser=p))
