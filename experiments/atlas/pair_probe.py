"""Locate loss of neighborhood information before and after the d-dimensional map."""
import math

import torch

from order_audit import ordered
from pair_eval import adjacency,groups
from pair_model import arguments,restore
from pair_pool import pool
from pair_train import MODES
from pilot import OUT
from report import table
from verify import encode


def projection(x,base,unit):
    """Best possible output error in the affine subspace of the fitted readout."""
    q = torch.linalg.qr(base.axes.double(),mode='reduced').Q
    error = []
    for b in x.split(128):
        v = b.double()-base.mean.double()
        error.append((v-(v@q)@q.T).norm(dim=1)*unit)
    a = torch.cat(error)
    return float(a.square().mean().sqrt()),int((a>.05).sum())


def distance_to_train(x,train,unit):
    """Evaluation only. No restriction by chart or feature representation."""
    r = []
    for b in x.split(128):
        best = b.new_full((len(b),),torch.inf,dtype=torch.float64)
        for c in train.split(512):
            d = torch.cdist(b.double(),c.double()).amin(1)
            best = best.minimum(d)
        r.append(best*unit)
    d = torch.cat(r)
    return float(d.median()),float(d.quantile(.95)),int((d>.1).sum())


def paired(models):
    """Ensure both input transform and all gate weights match exactly."""
    def params(m):
        return {k:v for k,v in m.state_dict().items() if k.startswith('moe.gate.')
                or k in ('autoencoder.'+s for s in ('mean','axes','radius','center','mat'))}
    states = [params(net) for net in models.values()]
    a = states[0]
    if not a or not all(a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
                        for b in states[1:]):
        raise ValueError('Unpaired gate or input transform.')


@torch.no_grad()
def run(cfg):
    folder = OUT/cfg.tag
    dest = folder/'probe.csv'
    if dest.exists():
        raise FileExistsError(dest)
    p = pool(cfg)
    data,factor = groups(cfg,p)
    unit = factor/math.sqrt(p.raw.shape[1])
    models = {m:restore(p,cfg,m,folder) for m in MODES}
    paired(models)
    net = models['point']
    base = net.autoencoder
    rows = []
    for split in ('train','test','union'):
        if split=='union' and cfg.name not in ('lo','cylinder'):
            continue
        x = (torch.cat([p.raw,data['test'].to(p.a)]) if split=='union' else data[split].to(p.a))
        h = torch.cat([encode(net,b) for b in x.split(64)])
        g = torch.cat([net.moe.gate(b) for b in h.split(64)])
        r = dict(split=split,n=len(x),paired=1)
        r['projection'],r['projection_bad'] = projection(x,base,unit)
        if split=='test':
            r['train_median'],r['train_p95'],r['train_far'] = distance_to_train(x,p.raw,unit)
        def record(stage,scores,z):
            row = adjacency(x,scores,z,unit)
            if cfg.name=='lo' and split!='union' and z.shape[-1]==1:
                row.update(ordered(scores,z[:,:,0],x.diff(dim=0).norm(dim=1)*unit))
            rows.append(dict(stage=stage,**r,**row))
            print(split,stage,row['far'],r['projection'],flush=True)
        if split=='train':
            idx = p.order.argsort()
            record('reference',p.scores[idx],p.ref[idx])
        a = torch.cat([(b-base.mean)@base.axes for b in x.split(64)])
        for stage,y in [('projection',a),('features',h)]:
            record(stage,g,y[:,None].expand(-1,p.K,-1))
        for mode,m in models.items():
            z = torch.cat([torch.stack([e(b)[1] for e in m.moe.experts],1) for b in h.split(64)])
            record(mode,g,z)
    table(dest,rows)


if __name__=='__main__':
    run(arguments())
