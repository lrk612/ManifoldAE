"""Separate the initial decoder from early coordinate alignment at fixed budget."""
import argparse
from types import SimpleNamespace

import torch

from pilot import OUT, SHAPES, load
from origin_charts import probe
from origin_geometry import geometry
from origin_noise import draws
from report import table


def run(name,seed,tag,device,mode='diffusion'):
    held = seed==29
    data_seed = 31 if held else 1
    original,distilled = ('originH1','originHD1') if held else ('originP1','originD1')
    folder = OUT/tag/f's{seed}'
    folder.mkdir(exist_ok=True,parents=True)
    dest = folder/f'{name}.csv'
    if dest.exists():
        raise FileExistsError(dest)

    results,robust = [],[]
    arms = [('original',original,'transfer',.5),('distilled',distilled,'transfer',.5)]
    if mode=='diffusion':
        arms.insert(0,('reset',distilled,'reset',.05))
    for key,source,initial,weight in arms:
        cfg = SimpleNamespace(tag=f'{tag}/{key}',data_seed=data_seed,source=source,
                              device=device,steps=6000,probes=[initial],align=weight)
        probe(name,mode,seed,cfg)
        net = load(name,f'{cfg.tag}/{initial}/{mode}/s{seed}').double()
        row = geometry(net,name,data_seed)
        meta = dict(name=name,seed=seed,data_seed=data_seed,arm=key,source=source,
                    probe=initial,align=weight)
        print('GEOMETRY',meta,'U',row['U_pl_pass'],row['U_overlap_pairs'],row['soft'],flush=True)
        results.append(dict(**meta,**row))
        robust.extend(dict(**meta,**row) for row in draws(net,name,data_seed))
    table(dest,results)
    table(folder/f'{name}_noise.csv',robust)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('name',choices=SHAPES)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--mode',choices=('clean','diffusion'),default='diffusion')
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.name,args.seed,args.tag,args.device,args.mode)
