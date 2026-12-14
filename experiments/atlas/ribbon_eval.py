"""Recheck buffered collisions, time edges, true switches and generation with fixed experts."""
import argparse
import math

import torch

from arc_access import alternatives
from arc_search import options,pack
from chord_check import generation
from connected_fit import inputs
from pilot import OUT
from readout_eval import splits
from receiver_eval import verify_codes
from report import table
from reserve_route import raw_scores
from ribbon_fit import restore
from ribbon_local import restore as local_model
from ribbon_path import diagnostics
from ribbon_score import scores
from scale_fit import build
from segment_contact import contact,subdivisions
from segment_mine import load
from verify import probabilities


def models(cfg,base,x,ts):
    params = base,x,cfg.routes,cfg.calib
    if cfg.release:
        from ribbon_relax import restore as released
        bank = released(*params,cfg.release)
        # The same normal and ordered controls have already been evaluated.
        del bank['ordered']
    else:
        initial = restore(*params,cfg.initial)
        new = local_model(*params,cfg.adjusted)
        bank = dict(normal=initial['normal'],free=initial['free'],trace=initial['trace'],
                    local=new['local'],ordered=new['ordered'],smooth=new['smooth'])
    verify_codes(dict(base=base,**bank),x[:128].double(),ts)
    for module in (lambda n:n.moe.experts,lambda n:n.autoencoder):
        reference = module(base).state_dict()
        for model in bank.values():
            other = module(model).state_dict()
            if reference.keys()!=other.keys() or any(not torch.equal(v,other[k]) for k,v in reference.items()):
                raise ValueError('Expected frozen experts and diffusion model.')
    return bank


def memberships(logit,k):
    """Use unscaled scores for the primary support, and a fixed tighter control."""
    src = logit.gather(2,k[:,None,None].expand(-1,2,1)).squeeze(2)
    diff = (logit.amax(2)-src).amax(1)
    return diff<.5,diff<.4,(logit.argmax(2)==k[:,None]).all(1)


def roots(base,bank,cache,unit):
    entries = [(k,p) for k,p in enumerate(cache) if len(p)]
    pts = torch.cat([p for k,p in entries])
    k = torch.cat([torch.full((len(p)//2,),a,device=pts.device,dtype=torch.long) for a,p in entries])
    raw = raw_scores(base,pts).view(len(k),2,-1)
    before = raw_scores(bank['normal'],pts).view_as(raw)
    live,_,top = memberships(before,k)
    if live.any():
        _,err = alternatives(base,pts.view(len(k),2,-1)[live],unit)
    for tag,net in bank.items():
        s = raw_scores(net,pts).view_as(raw)
        if not torch.isfinite(s).all() or ((s-raw).abs()>4.+1.e-8).any():
            raise ValueError('Exceeded the search budget.')
        current,narrow,owner = memberships(s,k)
        p = probabilities(net.moe,s.flatten(0,1)).view_as(s)
        joint = p.gather(2,k[:,None,None].expand(-1,2,1)).amin(1).flatten()
        removed = live&~current
        good = 0
        if live.any():
            ok = (err.gather(2,s[live].argmax(2,keepdim=True))<=.05).all((1,2))
            good = int((removed[live]&ok).sum())
        yield dict(tag=tag,total=len(k),active=int(current.sum()),narrow=int(narrow.sum()),
                   removed=int(removed.sum()),added=int((~live&current).sum()),handoff=good,
                   owned=int(owner.sum()),top_removed=int((top&~owner).sum()),
                   top_added=int((~top&owner).sum()),mass=float(joint.sum()),old_mass=float(joint[live].sum()))


def trace(bank,v,unit):
    values,vel = subdivisions(pack([v])[2],8)
    for tag,net in bank.items():
        r = contact(net,values,vel,unit)
        p = values[:,::2].flatten(0,1)
        diag = diagnostics(raw_scores(net,p).view(len(values),5,-1))
        yield dict(tag=tag,**r,**{'coarse_'+k:t for k,t in diag.items()})


@torch.no_grad()
def run(cfg):
    if cfg.train:
        raise ValueError('Held-out trajectories only.')
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    raw,_,x,scale,ts,ds = inputs(cfg)
    base = build(raw,x,cfg.fit)['base'].double().eval().requires_grad_(False)
    bank = models(cfg,base,x,ts)
    unit = scale/math.sqrt(x.size(1))
    if cfg.sample:
        # The global shrink and the unconstrained fit are training comparisons.
        chosen = {k:m.float() for k,m in bank.items() if k not in ('free','trace','penalty')}
        for seed in cfg.seeds:
            data = generation(cfg,chosen,ds,scale,ts,seed=seed)
            table(folder/f'{seed}.csv',[dict(seed=seed,**r) for r in data])
        return
    data,other = [],[]
    for split,v in splits(cfg,ds):
        path = v.double()
        if cfg.contact:
            data.extend(dict(split=split,**r) for r in trace(bank,path,unit))
        else:
            directory = cfg.fresh_roots if split in ('20270905','20270912') else cfg.roots
            cache = [p.to(path) for p in load(directory,base,pack([path]),split)]
            data.extend(dict(split=split,**r) for r in roots(base,bank,cache,unit))
            other.extend(dict(split=split,**r) for r in scores(bank,path,x.double(),scale,ts))
        print(split,len(data),flush=True)
    table(folder/('contact.csv' if cfg.contact else 'roots.csv'),data)
    if other:
        table(folder/'scores.csv',other)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('routes','calib','initial','adjusted'):
        p.add_argument('--'+key,required=True)
    p.add_argument('--contact',action='store_true')
    p.add_argument('--roots')
    p.add_argument('--fresh-roots')
    p.add_argument('--release')
    run(options(p))
