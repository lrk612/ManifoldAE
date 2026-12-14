"""How many original chart collisions can be handed over within a logit budget?"""
import argparse
import math

import torch

from arc_access import alternatives
from arc_gate import margin
from arc_search import pack
from connected_fit import inputs
from pilot import OUT
from readout_eval import splits
from report import table
from reserve_eval import bank_for
from reserve_fit import options_for
from reserve_route import raw_scores,restore
from scale_fit import build
from segment_mine import load


def price(scores,error,k):
    """Least span of score increments, allowing ties for the receiving winner."""
    if (scores.ndim!=3 or scores.size(1)!=2 or scores.shape!=error.shape or scores.size(2)<2 or
            k.shape!=(len(scores),) or (k<0).any() or (k>=scores.size(2)).any() or
            not torch.isfinite(scores).all() or not torch.isfinite(error).all() or (error<0).any()):
        raise ValueError('Expected finite scores and nonnegative errors on paired sites.')
    blocked = error>.05
    source = scores.gather(2,k[:,None,None].expand(-1,2,1))
    own = scores.amax(2,keepdim=True)-scores
    best = own.masked_fill(blocked,torch.inf).amin(2)
    exclude = torch.maximum(own,source+.5-scores)
    other = exclude.masked_fill(blocked,torch.inf).scatter(
        2,k[:,None,None].expand(-1,2,1),torch.inf).amin(2)
    return torch.maximum(other,best.flip(1)).amin(1)


def audit(bank,cache,unit):
    entries = [(k,p) for k,p in enumerate(cache) if len(p)]
    v = torch.cat([p for k,p in entries])
    k = torch.cat([torch.full((len(p)//2,),i,device=v.device,dtype=torch.long) for i,p in entries])
    raw = raw_scores(bank['base'],v).view(len(k),2,-1)
    before = raw_scores(bank['normal'],v).view_as(raw)
    active = margin(before,k).amin(1)>0
    group = v.view(len(k),2,-1)
    for tag,model in bank.items():
        if tag=='base':
            continue
        s = raw_scores(model,v).view_as(raw)
        if ((s-raw).abs()>4.+1.e-8).any():
            raise ValueError('Logit budget exceeded.')
        live = margin(s,k).amin(1)>0
        added = (~active)&live
        kept = active&live
        failed = dict(total=len(k),inside=int(active.sum()),kept=int(kept.sum()),
                      added=int(added.sum()),removed=int((active&~live).sum()))
        if not active.any():
            yield dict(tag=tag,**failed,impossible=0,budget=0,locked=0,handoff=0,missed=0)
            continue
        _,err = alternatives(model,group[active],unit)
        need = price(raw[active],err,k[active])
        score_only = price(raw[active],torch.zeros_like(err),k[active])
        both = (err.gather(2,s[active].argmax(2,keepdim=True))<=.05).all((1,2))
        success = (~live[active])&both
        if (success&(need>8.+1.e-8)).any():
            raise ValueError('Inconsistent handoff cost.')
        yield dict(tag=tag,**failed,impossible=int(torch.isinf(need).sum()),
                   budget=int((need>8.).sum()),locked=int((score_only>8.).sum()),
                   handoff=int(success.sum()),missed=int((live[active]&(need<=8.)).sum()))


@torch.no_grad()
def run(cfg):
    if cfg.train or cfg.sample:
        raise ValueError('Use held-out crossing caches only.')
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    raw,_,x,scale,_,ds = inputs(cfg)
    base = build(raw,x,cfg.fit)['base'].double().eval().requires_grad_(False)
    bank = restore(bank_for(cfg,base,x),x,cfg.offers)
    unit = scale/math.sqrt(x.size(1))
    records = []
    for split,v in splits(cfg,ds):
        directory = cfg.fresh_roots if split in ('20270905','20270912') else cfg.roots
        path = v.double()
        cache = [p.to(path) for p in load(directory,base,pack([path]),split)]
        records.extend(dict(split=split,**r) for r in audit(bank,cache,unit))
        print(split,records[-1],flush=True)
    table(folder/'budget.csv',records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('inverse','offers','roots','fresh-roots'):
        p.add_argument('--'+arg,required=True)
    run(options_for(p))
