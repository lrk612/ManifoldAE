"""Separate code adjustment from reconstruction using one frozen Gauss-Newton step."""
import argparse
import copy
from pathlib import Path

import torch

from pilot import ROOT,OUT
from chord_check import splits
from connected_fit import inputs
from coverage_probe import checkpoint
from held_pairs import pair_stats
from report import table
from secant_origin import inspect, _jacobians
from verify import encode


def step(decode,z,x):
    """Start from each point's own encoded coordinates. Reject any uphill update."""
    y = decode(z)
    t = _jacobians(decode,z)
    gram = t.transpose(1,2)@t
    scale = gram.diagonal(dim1=1,dim2=2).mean(1).clamp_min(1.e-12)
    ridge = 1.e-8*scale[:,None,None]*torch.eye(z.shape[1],device=z.device,dtype=z.dtype)
    dz = torch.linalg.solve(gram+ridge,t.transpose(1,2)@(x-y)[...,None])
    tangent = (t@dz).square().sum((1,2))
    proposal = z+dz.squeeze(2)
    new = decode(proposal)
    better = (new-x).square().sum(1)<(y-x).square().sum(1)
    return y,torch.where(better[:,None],new,y),torch.where(better[:,None],proposal,z),tangent


@torch.no_grad()
def probe(net,x,test,scale):
    """Adjust both ends of every pair. Keep gate and domain membership unchanged."""
    p = torch.cat([x,test])
    h = torch.cat([encode(net,b) for b in p.split(512)])
    score = net.moe.gate(h)
    support = score.amax(1,keepdim=True)-score<.5
    owner = score.argmax(1)
    unit2 = float(scale)**2/p.shape[1]
    for k,expert in enumerate(net.moe.experts):
        mask = support[:,k]
        count = int(mask[:len(x)].sum())
        obs = p[mask]
        z = expert.encoder(h[mask])
        active = owner[mask]==k
        active[:count] = False
        if not len(obs):
            raise ValueError('Empty chart.')
        def decode(code):
            return net.autoencoder.decode(expert.decoder(code))
        y,adj,new_z,tangent = step(decode,z,obs)
        if not torch.isfinite(y+adj).all() or not torch.isfinite(new_z).all():
            raise FloatingPointError('Nonfinite reconstruction or code.')
        result = dict(expert=k,owned=int(active.sum()),train_support=count,
                      test_support=len(obs)-count,tangent_sq=float(tangent[active].sum())*unit2)
        for tag,pred,code in [('direct',y,z),('corrected',adj,new_z)]:
            residual = pred-obs
            err = residual[active].square().sum(1)*unit2
            result[tag+'_sq'] = float(err.sum())
            result[tag+'_errors'] = int((err>.05**2).sum())
            verdict = pair_stats(obs,residual,code,count)
            for key,value in verdict.items():
                result[tag+'_'+key] = value
        yield result


def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    ref,_,x,scale,ts,ds = inputs(cfg)
    x = x.double()
    tests = list(splits(cfg,ds))
    if cfg.name=='ks':
        cfg.bursts = True
        tests.extend(splits(cfg,ds))
    statistics,updates = [],[]
    for split,tracks in tests:
        if split=='standard':
            continue
        points = tracks.flatten(0,1).double()
        for tag in cfg.models:
            net = copy.deepcopy(ref)
            net.load_state_dict(checkpoint(OUT/tag/f'{cfg.name}.pth')['model'])
            net = net.double().eval().requires_grad_(False)
            info = dict(name=cfg.name,K=net.moe.n_experts,tag=tag,split=split)
            values = list(probe(net,x,points,scale))
            angles = inspect(net,x,points)
            for r in angles:
                if r['bad']!=values[r['expert']]['direct_'+r['pair_type']+'_bad']:
                    raise ValueError('Inconsistent set of failing pairs.')
            updates.extend(dict(**info,**row) for row in values)
            statistics.extend(dict(**info,**row) for row in angles)
            print(split,tag,'train / test / cross',
                  [sum(v[m+'_'+k+'_bad'] for v in values) for m in ('direct','corrected')
                   for k in ('train','test','cross')],flush=True)
    table(dest/'steps.csv',updates)
    table(dest/'angles.csv',statistics)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=['ks','lorenz'])
    p.add_argument('tag')
    p.add_argument('start')
    p.add_argument('models',nargs='+')
    p.add_argument('--device',default='cuda')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--seeds',type=int,nargs='+',default=[20261217])
    p.set_defaults(bursts=False)
    torch.set_num_threads(1)
    run(p.parse_args())
