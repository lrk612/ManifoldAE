"""Fit the linear child gate at observed training seams with every decoder frozen."""
import argparse
import copy

import torch

from arc_search import pack,positions
from chart_boundary import branches
from connected_fit import inputs
from handoff_bank import settings
from handoff_fit import audit,bundle,load
from handoff_margins import margins
from handoff_split import mapping,scatter
from pact_decode import training_ties
from pilot import OUT,save_state
from report import table
from scale_data import training
from step_eval import arguments
from verify import encode


MODES = ('scalar','linear','angle','refresh')


def design(x):
    return torch.cat([x,x.new_ones((len(x),1))],1)


def regress(theta,frames,roots,ties,decoded,room):
    """Keep the initial scores and suppress the decoded score at sibling switches."""
    def anchors(x):
        a = design(x)
        return scatter(a/(.5+(a@theta).abs())[:,None])
    c = anchors(frames)+anchors(roots)+4*scatter(design(ties))
    c.diagonal().add_((.001*c.diag().mean()).clamp_min(1.e-12))
    # Parent exits cannot be repaired with the child gate.
    live = room>0
    v = design(decoded[live])/room[live].clamp_min(.05)[:,None]
    penalty = scatter(v)
    updated = torch.linalg.solve(c+penalty,c@theta)
    scalar = (theta@c@theta)/(theta@(c+penalty)@theta)
    def risk(w):
        return float((w@penalty@w).clamp_min(0))
    return updated,float(scalar),dict(n=len(room),eligible=len(v),before=risk(theta),
                 scalar_risk=risk(theta)*float(scalar)**2,linear_risk=risk(updated))


def contacts(net,data):
    p,_,pair,_ = training_ties(net,data)
    a,b = mapping(net)[pair].unbind(1)
    live = a==b
    p,pair = p[live],pair[live]
    decoded = branches(net,p,pair).flatten(0,1)
    s,_ = margins(net,decoded)
    room = .5-s.gather(1,pair.repeat_interleave(2,0)).amax(1)
    return a[live],encode(net,p),encode(net,decoded),room


def step(net,initial,h,k,roots,data,mode):
    """Use the original teacher, even when the training contact set is refreshed."""
    label,tie,y,room = contacts(net,data)
    gate,ref = net.moe.gate,initial.moe.gate
    scores = gate.parent(h)
    rows = []
    for i,chart in enumerate(gate.charts.tolist()):
        frames = h[scores.amax(1)-scores[:,chart]<.5]
        subset = label==chart
        use = subset.repeat_interleave(2)
        theta = torch.cat((ref.weight[i],ref.bias[i:i+1]))
        updated,scalar,r = regress(theta,frames,roots[k==chart].flatten(0,1),
                                   tie[subset],y[use],room[use])
        factor = 1.
        if mode=='scalar':
            updated,factor = theta,scalar
        elif mode=='angle':
            factor = float(.5/(design(frames)@updated).abs().quantile(.1).clamp_min(1.e-7))
        if (not torch.isfinite(updated).all()) or not factor>0:
            raise ArithmeticError('Nonfinite split update.')
        gate.weight[i].copy_(updated[:-1])
        gate.bias[i].copy_(updated[-1])
        gate.gain[i] = factor
        rows.append(dict(chart=chart,frames=len(frames),factor=factor,scalar=scalar,**r))
    net.float().double()
    return rows


@torch.no_grad()
def train(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    base,_,x,_,_,_ = inputs(cfg)
    origin,r = bundle(cfg,base)
    start = load(cfg,base,'center')
    initial = load(cfg,base,'center_fit').double()
    obs,_,data = pack([p.to(x.device,torch.double) for p in training(cfg,x,tracks_only=True)])
    h = encode(initial,obs)
    roots = encode(initial,positions(data,r['pair'],r['t'])).view(len(r['k']),2,-1)
    rows,checks = [],[]
    for mode in cfg.modes:
        net = copy.deepcopy(initial)
        gate = net.moe.gate
        gate.register_buffer('gain',torch.ones_like(gate.bias))
        for j in range(4 if mode=='refresh' else 1):
            stats = step(net,initial,h,r['k'],roots,data,mode)
            rows.extend(dict(tag=mode,iteration=j+1,**row) for row in stats)
        net.float()
        before = copy.deepcopy(start)
        before.moe.gate = copy.deepcopy(net.moe.gate)
        for tag,model,teacher in [(mode,before,start),(mode+'_fit',net,initial)]:
            old = teacher.state_dict()
            for key,value in model.state_dict().items():
                if not key.startswith('moe.gate.') and not torch.equal(value,old[key].to(value)):
                    raise ValueError('Changed a frozen encoder or decoder.')
            save_state(dest/f'{tag}.pth',dict(model=model.state_dict(),tag=tag,peak=True,
                       start=cfg.start,parent=cfg.parent,models=cfg.models,bank=cfg.bank))
        row = audit(origin,net,obs.float(),mode)
        checks.append(row)
        print(row,flush=True)
    table(dest/'learn.csv',rows)
    table(dest/'training.csv',checks)


if __name__=='__main__':
    p = settings(argparse.ArgumentParser(description=__doc__))
    p.add_argument('--bank',required=True)
    p.add_argument('--fit',required=True,help='Original center checkpoints.')
    p.add_argument('--modes',nargs='+',default=MODES,choices=MODES)
    train(arguments(parser=p))
