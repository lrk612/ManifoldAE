"""Match the Lorenz chart pipeline with a clean-only encoder at the same budget."""
import argparse
from copy import deepcopy
import math
from types import SimpleNamespace

import torch

from ability_fit import train_gate
from chart_boundary import probe
from cross_flow_eval import trajectory
from flow_test import heldout
from holdout import neighborhood
from join_flow import summarize
from join_train import fit
from origin_charts import probe as charts, read
from origin_fit import fit as pretrain
from pilot import OUT, load, prepare, save_state
from report import table

ARMS = ('dual','secant','joint','difference')


def train(tag,seed,device):
    x = prepare('lorenz',1)[1]
    cfg = SimpleNamespace(tag=tag,mode='clean',seed=seed,data_seed=1,device=device,
                          batch=256,steps=100000)
    pretrain('lorenz',cfg)
    clean = read(tag,'lorenz','clean',seed,1)
    diffusion = read('crossFlow/global','lorenz','diffusion',seed,1)
    for k in ('initial','rng','observations','batch','steps','seed','data_seed'):
        if clean['meta'][k]!=diffusion['meta'][k]:
            raise ValueError(f'Mismatched Phase 1 {k}')
    nn = neighborhood(x.numpy(),2)[0]
    cfg = SimpleNamespace(tag=tag,source=tag,data_seed=1,seed=seed,device=device,
                          steps=6000,probes=['transfer'],align=.5,nn=nn,pair_nn=40)
    charts('lorenz','clean',seed,cfg)
    key = f'{tag}/transfer/clean/s{seed}'
    args = torch.load(OUT/key/'lorenz.pth',map_location='cpu',weights_only=True)['args']
    base = load('lorenz',key,device)
    points = x.to(device).contiguous()
    gate = train_gate(base,points,seed,'set',.05)
    if gate['observations']!=clean['meta']['observations']:
        raise ValueError('Different observations')
    table(OUT/tag/f'lorenz_{seed}_gate.csv',[dict(seed=seed,nn=nn,initial=clean['meta']['initial'],
                                                rng=clean['meta']['rng'],**gate)])
    records = []
    for arm in ('start',*ARMS):
        net = deepcopy(base)
        if arm!='start':
            info = fit(net,points,seed,arm)
            if info['gate']!=gate['new']:
                raise ValueError('Gate changed')
            records.append(dict(seed=seed,arm=arm,**info))
        path = OUT/tag/arm/f's{seed}'/'lorenz.pth'
        path.parent.mkdir(exist_ok=True,parents=True)
        if path.exists():
            raise FileExistsError(path)
        save_state(path,dict(model=net.state_dict(),args=args,data_seed=1))
    table(OUT/tag/f'lorenz_{seed}_train.csv',records)


def models(tag,seed):
    original = load('lorenz',f'{tag}/transfer/clean/s{seed}').double()
    yield 'original',original
    start = load('lorenz',f'{tag}/start/s{seed}').double()
    for k,v in original.state_dict().items():
        if not k.startswith('moe.gate.') and not torch.equal(v,start.state_dict()[k]):
            raise ValueError('Gate-only control changed experts')
    yield 'start',start
    for arm in ARMS:
        net = load('lorenz',f'{tag}/{arm}/s{seed}').double()
        for k,v in net.state_dict().items():
            if not k.startswith(('moe.experts.','autoencoder.decoder.')) and not torch.equal(v,start.state_dict()[k]):
                raise ValueError(k)
        yield arm,net


@torch.no_grad()
def evaluate(tag,seed):
    ds,x,*_ = prepare('lorenz',1)
    tracks = heldout(ds).double()
    radius = float((x-x.mean(0)).square().sum(1).mean().sqrt())
    all_models = dict(models(tag,seed))
    results = []
    original,start = all_models.pop('original'),all_models.pop('start')
    for group in [{'base':original},{'base':start,**all_models}]:
        for tie in probe(group,tracks,math.sqrt(x.size(1))/radius):
            if tie['policy']!='hermite':
                continue
            key = tie.pop('tag')
            arm = ('original' if len(group)==1 else 'start') if key=='base' else key
            summary,edges = trajectory(group[key],tracks,radius)
            if key=='base':
                reference = edges
            r = summarize(seed,arm,tracks,summary,edges,tie,reference)
            if arm=='original':
                for k in ('persistent','rescued','damaged'):
                    r.pop(k)
            results.append(r)
            print(arm,r['switches'],r['fail'],r['c1_p95'],r['hard'],flush=True)
    table(OUT/tag/f'lorenz_{seed}_flow.csv',results)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--eval',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.eval:
        evaluate(args.tag,args.seed)
    else:
        train(args.tag,args.seed,args.device)
