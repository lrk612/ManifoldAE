"""Audit actual ties inside each frame interval, including hidden return trips."""
import argparse
import math

import torch

from arc_search import options,pack
from chart_boundary import branches,interpolate,locate
from connected_fit import inputs
from pilot import OUT
from readout_eval import splits
from report import table
from scale_fit import build
from segment_eval import member
from segment_select import load
from verify import encode


def subdivisions(data,parts):
    """Evaluate the original Hermite curve, retaining its exact rescaled derivatives."""
    if parts<1:
        raise ValueError('Expected at least one interval.')
    samples = [interpolate(data,i/parts,'hermite') for i in range(parts+1)]
    return tuple(torch.stack(a,1) for a in zip(*samples))


def brackets(values,velocities,owner):
    if (values.shape!=velocities.shape or values.shape[:2]!=owner.shape or owner.size(1)<2):
        raise ValueError('Different path and owner shapes.')
    parts = owner.size(1)-1
    e,i = torch.where(owner[:,:-1]!=owner[:,1:])
    pair = torch.stack((owner[e,i],owner[e,i+1]),1)
    sub = values[e,i],values[e,i+1],velocities[e,i]/parts,velocities[e,i+1]/parts
    routine = owner[:,0]!=owner[:,-1]
    if len(e)<int(routine.sum()):
        raise ArithmeticError('Lost a time edge.')
    return pair,sub,dict(switches=int(routine.sum()),brackets=len(e),
                         hidden=int((~routine[e]).sum()),multi=int((e.bincount()>1).sum()))


def contact(net,values,vel,unit):
    def scores(x):
        return net.moe.gate(encode(net,x))
    labels = torch.cat([scores(u).argmax(1) for u in values.flatten(0,1).split(1024)])
    pair,sub,stats = brackets(values,vel,labels.reshape(values.shape[:2]))
    if not len(pair):
        raise ValueError('No switches in the selected trajectories.')
    p,v,ok,err = locate(scores,sub,pair,'hermite')
    p,v,pair = p[ok],v[ok],pair[ok]
    y,dy = branches(net,p,pair,v)
    inside = member(net,y.flatten(0,1),pair.repeat_interleave(2,0)).view(-1,2)
    error = (y-p[:,None]).norm(dim=2)*unit
    accurate = error<=.05
    # The derivative of the actual mixture also includes changes in weights.
    def soft(x):
        return net(.99*x,x.new_full((len(x),1),.99))[0]
    pushed = torch.cat([torch.func.jvp(soft,(u,),(a,))[1]
                        for u,a in zip(p.split(256),v.split(256))])
    stats.update(valid=len(p),eq_error=err,interrupted=int((~ok).sum()),
                 failed=int((~(accurate&inside)).sum()),outside=int((~inside).sum()),
                 inaccurate=int((~accurate).sum()),soft_bad=int(((pushed-v).norm(dim=1)>=1.).sum()))
    for key,q in [('gap',(y[:,0]-y[:,1]).norm(dim=1)*unit),
                  ('velocity',(dy[:,0]-dy[:,1]).norm(dim=1)),
                  ('soft_velocity',(pushed-v).norm(dim=1))]:
        if not torch.isfinite(q).all():
            raise ValueError('Invalid contact differential.')
        stats[key+'_p95'],stats[key+'_max'] = float(q.quantile(.95)),float(q.max())
    return stats


@torch.no_grad()
def run(cfg):
    if cfg.train or cfg.sample:
        raise ValueError('Use held-out observations only.')
    raw,_,x,scale,_,ds = inputs(cfg)
    base = build(raw,x,cfg.fit)['base'].double().eval()
    bank = load(base,x,cfg.routes,cfg.calib)
    unit = scale/math.sqrt(x.size(1))
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    rows = []
    for split,v in splits(cfg,ds):
        values,vel = subdivisions(pack([v.double()])[2],cfg.parts)
        for tag in ('base','selected','normal'):
            stats = contact(bank[tag],values,vel,unit)
            print(split,tag,stats['failed'],stats['valid'],stats['hidden'],stats['soft_bad'],flush=True)
            rows.append(dict(split=split,tag=tag,parts=cfg.parts,**stats))
    table(folder/'contact.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--routes',required=True)
    p.add_argument('--calib',required=True)
    run(options(p))
