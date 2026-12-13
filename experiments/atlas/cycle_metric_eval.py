"""Test calibrated scores on the same tracks and switches, without editing the experts."""
import argparse
import copy
from pathlib import Path

import torch

from pilot import OUT,ROOT
from connected_fit import inputs
from cycle_gate import groups
from cycle_metric import variants
from held_pairs import check
from joint_eval import evaluate
from prior import graph
from readout_eval import splits
from chord_check import generation
from report import table
from transition_check import transition_check
from verify import encode


@torch.no_grad()
def explicit(net,x,ts):
    t = torch.linspace(ts,.99,len(x),device=x.device)[:,None]
    noise = torch.randn(x.shape,device=x.device,generator=torch.Generator(device=x.device).manual_seed(31))
    u = t*x+(1-t)*noise
    h = net.autoencoder.encode(u,t)
    y = torch.stack([net.autoencoder.decode(e(h)[0]) for e in net.moe.experts],1)
    p = net.moe.gate.logits(h,t,y).softmax(1)
    z = (p[:,:,None]*y).sum(1)
    predicted,weights = net(u,t)
    error = float((predicted-z).abs().max())
    torch.testing.assert_close(predicted,z,atol=5.e-5,rtol=5.e-5)
    torch.testing.assert_close(weights[...,0],p,atol=5.e-5,rtol=5.e-5)
    torch.testing.assert_close(net(u,t,hard=True)[0],y[torch.arange(len(x),device=x.device),p.argmax(1)],
                               atol=5.e-5,rtol=5.e-5)
    return error


@torch.no_grad()
def run(cfg,builder=None):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    ref,_,x,scale,ts,ds = inputs(cfg)
    ref.eval().requires_grad_(False)
    models = variants(ref,x,cfg.tails) if builder is None else builder(ref,x,dest)
    adj,_ = graph(x.cpu().numpy(),8)
    checks = {}
    h = encode(ref,x)
    labels = ref.moe.gate(h).argmax(1)
    for tag,net in models.items():
        delta = explicit(net,x[:128],ts) if hasattr(net.moe.gate,'logits') else None
        score = net.moe.gate(h)
        n = int((score.argmax(1)!=labels).sum())
        pred,w = net(.99*x[:256],x.new_full((256,1),.99))
        torch.testing.assert_close(w[:,:,0],net.moe.gate(encode(net,x[:256])).softmax(1))
        checks[tag] = dict(train_changed=n,soft_check=delta,**groups(net,x,adj))
        print(tag,checks[tag],flush=True)
    tests,pairs = [],[]
    for split,tracks in splits(cfg,ds):
        for row in evaluate(cfg.name,models,tracks,scale,x,2):
            tag = row['tag']
            model = models[tag]
            metrics = transition_check(model,tracks,scale)
            if metrics.pop('switch_count')!=row['switches']:
                raise ValueError('Inconsistent switch set.')
            result = list(check(copy.deepcopy(model).double(),x.double(),tracks.flatten(0,1).double()))
            pairs.extend(dict(name=cfg.name,K=row['K'],tag=tag,split=split,**r) for r in result)
            bad = [sum(r[k+'_bad'] for r in result) for k in ('train','test','cross')]
            print(tag,split,'bad',bad,'near',row['actual_bad'],'failed',row['switches']-row['both'],
                  'switches',row['switches'],flush=True)
            tests.append(dict(split=split,**row,**metrics,**checks[tag]))
    table(dest/'tests.csv',tests)
    table(dest/'pairs.csv',pairs)
    if cfg.sample:
        sample_models = models if builder is None else {k:m for k,m in models.items() if k!='base'}
        table(dest/'samples.csv',generation(cfg,sample_models,ds,scale,ts))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('ks','lorenz'))
    p.add_argument('tag')
    p.add_argument('start')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--seeds',type=int,nargs='+',default=[20261219,20261220])
    p.add_argument('--sample',action='store_true')
    p.add_argument('--tails',action='store_true')
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args())
