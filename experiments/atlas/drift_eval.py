"""Contrast sibling-domain failures at the trained width and a matched collision count."""
import math
from collections import defaultdict

import torch

from chart_boundary import branches
from drift_graph import fragments
from handoff_eval import run
from handoff_margins import margins,switches
from handoff_sample import parser
from handoff_split import mapping
from report import table
from step_eval import arguments


def limit(deficit,penalty):
    """Both labels must remain active. Return their first exit as the penalty increases."""
    if deficit.shape!=penalty.shape or not (penalty>=0).all():
        raise ValueError('Expected a nonnegative child penalty for every deficit.')
    raw = torch.where(penalty>0,(.5-deficit)/penalty,torch.inf)
    return torch.where(deficit<.5,raw,0.)


def cap(thresholds,budget):
    """Smallest multiplier meeting the cap. None means even a hard split fails."""
    if budget<0:
        raise ValueError('Negative collision budget.')
    q = thresholds[thresholds>0]
    if q.numel()<=budget:
        # Any positive scale below the smallest exit keeps all copies.
        return min(1.,float(q.min())/2) if len(q) else 1.
    cut = float(q.topk(budget+1).values[-1])
    return cut if math.isfinite(cut) else None


def crossing(net,q,k):
    d,v = margins(net,q)
    t = limit(d,v)
    return torch.where(mapping(net)[None]==k[:,None],torch.minimum(t[::2],t[1::2]),0.)


def replay(net,p,pair,unit):
    y = branches(net,p,pair).flatten(0,1)
    bad = (y-p.repeat_interleave(2,0)).norm(dim=1)*unit>.05
    a,b = [v.gather(1,pair.repeat_interleave(2,0)) for v in margins(net,y)]
    t = limit(a,b).amin(1)
    parent = mapping(net)[pair]
    inner = (parent[:,0]==parent[:,1]).repeat_interleave(2)
    def result(factor):
        parent_exit = t<=0
        extra = ~bad&~parent_exit&(t<=factor)
        fail = bad|parent_exit|extra
        return dict(n=len(t),inaccurate=int(bad.sum()),parent_exit=int((~bad&parent_exit).sum()),
                    child_exit=int(extra.sum()),failed=int(fail.sum()),internal=int(inner.sum()),
                    internal_failed=int((fail&inner).sum()),internal_extra=int((extra&inner).sum()))
    return result


def matched(bank,q,k,data,unit):
    """The cap is a held-out diagnostic. No factor from here is used in training or sampling."""
    budget = int((crossing(bank['center'],q,k)>1).sum())
    for mode,net in bank.items():
        if mode=='base' or mode.endswith('_fit'):
            continue
        t = crossing(net,q,k)
        p,pair = switches(net,data)
        start = replay(net,p,pair,unit)
        after = replay(bank[mode+'_fit'],p,pair,unit)
        def row(test,fn,factor):
            live = t>factor
            return dict(tag=mode,test=test,budget=budget,factor=factor,after=int(live.any(1).sum()),
                        copies=int(live.sum()),**fn(factor))
        yield row('start',start,1.)
        yield row('fit',after,1.)
        yield row('floor',after,0.)
        cut = cap(t,budget)
        if cut is not None:
            yield row('matched',after,cut)


class Inspect:
    def __init__(self):
        self.log = defaultdict(list)

    def __call__(self,key,bank,buf,q,k,data,unit,dest):
        for name,records in [('fragments',fragments(bank,buf)),('matched',matched(bank,q,k,data,unit))]:
            self.log[name].extend(dict(split=key,**r) for r in records)
            table(dest/(name+'.csv'),self.log[name])


if __name__=='__main__':
    p = parser()
    p.add_argument('--search-gates',required=True)
    p.add_argument('--center-fit',required=True)
    run(arguments(parser=p),inspect=Inspect())
