"""Use the existing boundary-persistence rule, holding the secant neighbors fixed."""
import argparse
from types import SimpleNamespace

import torch

from origin_charts import probe
from cover import choose
from holdout import neighborhood
from origin_geometry import geometry
from origin_noise import draws
from pilot import OUT, SHAPES, SYSTEMS, load, prepare
from report import table


def inspect_graph(tag,name,seed):
    x = prepare(name,seed)[1].numpy()
    d = SYSTEMS[name][0]
    nn,small,large,shared = neighborhood(x,d)
    row = dict(name=name,data_seed=seed,k=nn,small=small,large=large,shared=shared)
    if nn!=40:
        for k in (40,nn):
            row[f'stress_{k}'] = choose(x,d,29,nn=k,factors=(4,))[1][0][1]
    folder = OUT/tag
    folder.mkdir(exist_ok=True,parents=True)
    table(folder/f'{name}_{seed}.csv',[row])
    print(row,flush=True)
    return nn


def transfer(tag,name,mode,stage,seed,device):
    data_seed = 31 if seed==29 else 1
    nn = neighborhood(prepare(name,data_seed)[1].numpy(),SYSTEMS[name][0])[0]
    if nn==40:
        raise ValueError('Rule keeps the existing results.')
    sources = ('originH1','originHD1') if seed==29 else ('originP1','originD1')
    cfg = SimpleNamespace(tag=f'{tag}/{stage}',data_seed=data_seed,
                          source=sources[int(stage=='distilled')],device=device,
                          steps=6000,probes=['transfer'],align=.5,nn=nn,pair_nn=40)
    probe(name,mode,seed,cfg)
    net = load(name,f'{cfg.tag}/transfer/{mode}/s{seed}').double()
    row = dict(name=name,seed=seed,data_seed=data_seed,stage=stage,mode=mode,
               graph=nn,pair_nn=40,align=.5)
    path = OUT/tag/f'{name}_{seed}_{mode}_{stage}'
    table(path.with_suffix('.csv'),[dict(**row,**geometry(net,name,data_seed))])
    table(path.with_name(path.name+'_noise.csv'),[dict(**row,**r) for r in draws(net,name,data_seed)])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('name',choices=SHAPES)
    p.add_argument('--fit',nargs=2,metavar=('MODE','STAGE'))
    p.add_argument('--seed',type=int,default=29)
    p.add_argument('--device',default='cuda')
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.fit:
        if args.fit[0] not in ('clean','diffusion') or args.fit[1] not in ('original','distilled'):
            p.error('Expected clean/diffusion and original/distilled')
        transfer(args.tag,args.name,*args.fit,args.seed,args.device)
    else:
        for s in (1,31):
            inspect_graph(args.tag,args.name,s)
