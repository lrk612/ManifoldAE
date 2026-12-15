"""At which step did a training root stop being eligible for the alignment loss?"""
import argparse
import math

import torch

from arc_search import knots,pack
from braid_bank import nearest,windows
from connected_fit import inputs
from corridor_eval import restore
from coverage_probe import checkpoint
from pilot import OUT
from ramp_safe import apply_chart
from report import table
from scale_data import training
from separator_rank import contains,keys
from step_eval import arguments
from verify import encode


def funnel(code,dist,filters):
    """Use maximum observed separation to count a repeated segment pair only once."""
    unique,ix = code.unique(return_inverse=True)
    gap = dist.new_zeros(len(unique)).scatter_reduce_(0,ix,dist,reduce='amax')
    mask = unique.new_ones(len(unique),dtype=torch.bool)
    rows = []
    for cutoff in (0.,.01,.05,.1):
        live = mask&(gap>cutoff)
        r = dict(cutoff=cutoff,n=int(live.sum()))
        for key,flag in filters.items():
            live = live&contains(code[flag],unique)
            r[key] = int(live.sum())
        rows.append(r)
    return rows


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    base,_,x,scale,_,_ = inputs(cfg)
    raw = checkpoint(OUT/cfg.bank/'windows.pth')
    bank = raw['bank']
    source = checkpoint(OUT/cfg.roots/'roots.pth')
    for record in (raw,source):
        if (record['name'],record['start'],record['models'])!=(cfg.name,cfg.start,cfg.models):
            raise ValueError('Inconsistent mining inputs.')
    model = restore(cfg,base,'band').double()
    obs,ids,data = pack([v.to(x.device,torch.double) for v in training(cfg,x,tracks_only=True)])
    root = {a:v.to(x.device) for a,v in source['roots'].items()}
    pair,k = root['pair'].sort(1).values,root['k']
    if not torch.equal(keys(k,ids[pair],len(obs)),root['code']):
        raise ValueError('Mismatched trajectory indices.')
    pts = knots(data,8)
    near = nearest(pts[:,4],ids,raw['width'])
    def flat(a):
        return a[:,0]*len(ids)+a[:,1]
    close = contains(flat(near),flat(pair))
    inside,aligned,cross = [],[],[]
    for j,c in zip(pair.split(256),k.split(256)):
        q = pts[j]
        h = encode(model,q.flatten(0,2))
        s = model.moe.gate(h)
        label = c.repeat_interleave(18)
        use = s.amax(1)-s.gather(1,label[:,None]).flatten()<.5
        z = apply_chart(model,'encoder',h,label).view(len(c),18,2)
        z = torch.bmm(z,bank['transform'].to(z)[c]).view(len(c),2,9,2)
        ok,*_,signs = windows(q,z,scale/math.sqrt(x.size(1)))
        inside.append(use.view(len(c),18).all(1))
        aligned.append(ok)
        cross.append(signs[:,2])
    live,ok,flip = map(torch.cat,(inside,aligned,cross))
    info = bank['latent']
    selected = keys(info['k'].to(ids),ids[info['pair'].to(ids)],len(obs))
    if not torch.equal(close&live&ok&flip,contains(selected,root['code'])):
        raise ArithmeticError('Did not reproduce the original filter.')
    for order,stages in [('original',dict(near=close,member=live,aligned=ok,flip=flip)),
                         ('all_pairs',dict(member=live,aligned=ok,flip=flip))]:
        data = funnel(root['code'],root['gap'],stages)
        print(order,data,flush=True)
        table(dest/(order+'.csv'),data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('models','bank','roots'):
        p.add_argument('--'+name,required=True)
    run(arguments(parser=p))
