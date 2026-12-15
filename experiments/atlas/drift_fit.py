"""Place a split using training reconstruction drift, then calibrate its overlap."""
import argparse

import torch

from chart_boundary import branches
from handoff_bank import settings
from handoff_fit import run
from handoff_margins import margins
from handoff_split import clone,cut,mapping,ratio,scatter
from pact_decode import training_ties
from step_eval import arguments
from verify import encode


ARMS = {'wide':(0,True),'residual':(1,False),'guarded':(1,True),
        'strong':(16,False),'strongwide':(16,True)}


def direction(h,roots,step,residual,strength):
    """Measure drift relative to the original denominator along the initial axis."""
    mid = roots.mean(1)
    delta = roots[:,0]-roots[:,1]
    gram = scatter(mid-mid.mean(0))+scatter(step)+.01*scatter(h-h.mean(0))
    ridge = (.01*gram.diag().mean()).clamp_min(1.e-12)
    w = ratio(delta,gram,ridge=ridge)
    drift = scatter(residual)
    size = (w@gram@w+ridge)/(w@drift@w).clamp_min(1.e-14)
    if not strength:
        return w,0.
    weight = strength*size
    return ratio(delta,gram+weight*drift,ridge=ridge),float(weight)


def width(deficit,penalty):
    """Use both labels at each sibling tie. Exclude exits from the parent domain."""
    ok = (deficit<.5).all(1)
    if not ok.any():
        return 1.,0,0.
    risk = (penalty[ok]/(.5-deficit[ok])).amax(1)
    q = float(risk.quantile(.95))
    return .9/max(.9,q),int(ok.sum()),q


def calibrated(net,data):
    p,_,pair,_ = training_ties(net,data)
    a,b = mapping(net)[pair].unbind(1)
    same = a==b
    y = branches(net,p[same],pair[same]).flatten(0,1)
    labels = pair[same].repeat_interleave(2,0)
    d,r = [v.gather(1,labels) for v in margins(net,y)]
    use = a[same].repeat_interleave(2)
    return {k:width(d[use==k],r[use==k]) for k in net.moe.gate.charts.tolist()}


@torch.no_grad()
def split(net,h,ids,roots,k,mode,data):
    strength,widen = ARMS[mode]
    s = net.moe.gate(h)
    charts = k.unique()
    w,b,stats = [],[],[]
    for label in charts.tolist():
        live = s.amax(1)-s[:,label]<.5
        left = ids[live[ids]&live[ids+1]]
        if len(left)==0 or int(live.sum())<8:
            raise ValueError('Insufficient training observations.')
        u = h[live]
        x = net.autoencoder.decode(net.moe.experts[label](u)[0])
        residual = encode(net,x)-u
        step = h[left+1]-h[left]
        pairs = roots[k==label]
        axis,multiplier = direction(u,pairs,step,residual,strength)
        v,t,row = cut(u,pairs,step,'center',axis=axis)
        w.append(v)
        b.append(t)
        stats.append(dict(tag=mode,chart=label,frames=len(u),edges=len(left),
                          multiplier=multiplier,drift_rms=float((residual@v).square().mean().sqrt()),
                          **row))
    child = clone(net,charts,torch.stack(w),torch.stack(b),peak=True)
    # Calibrate the actual float checkpoint plane in double precision. A raw
    # quantile can otherwise put a training frame exactly on the threshold.
    child.float().double()
    factors = calibrated(child,data)
    gate = child.moe.gate
    gate.register_buffer('gain',torch.ones_like(gate.bias))
    for i,row in enumerate(stats):
        label = row['chart']
        factor,n,q = factors[label]
        scale = factor if widen else 1.
        gate.gain[i] = scale
        z = (roots[k==label]@gate.weight[i]+gate.bias[i])*scale
        kept = (z.amin(1)<-.5)&(z.amax(1)>.5)
        row.update(eligible=n,q95=q,factor=scale,retained=int(kept.sum()))
    return child,stats


if __name__=='__main__':
    p = settings(argparse.ArgumentParser(description=__doc__))
    p.add_argument('--bank',required=True)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--modes',nargs='+',default=list(ARMS),choices=list(ARMS))
    run(arguments(parser=p),splitter=split)
