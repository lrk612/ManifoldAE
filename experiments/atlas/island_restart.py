"""Measure the K8 initialization on surfaces with observed conflicts at K4."""
import argparse

import torch

from ability_fit import checkpoint
from chord_draw import calibrated,sample_rows
from island_surface import location,measure
from island_surface_draw import points,reconstruction
from join_train import network
from origin_charts import read
from origin_fit import digest
from pilot import prepare,load
from report import rows,table
from sector_split import targets


@torch.no_grad()
def run(tag,name,seed,device,geometry=False):
    key = name,'diffusion',seed
    parent = location('islandSurface',*key)
    fit = rows(parent/'training.csv')[0]
    # A restart is triggered by training conflicts, never by a validation metric.
    if not int(fit['selected']):
        return
    folder = location(tag,*key)
    if geometry:
        paths = [folder/(file+'.csv') for file in ('geometry','charts')]
        if any(p.exists() for p in paths):
            raise FileExistsError(folder)
        net = network('joinDiff',name,seed,'difference').double()
        meta = dict(name=name,seed=seed,arm='restart',data_seed=1)
        stats,charts = measure(net,name,192)
        table(paths[0],[dict(**meta,**stats)])
        table(paths[1],[dict(**meta,grid=192,**c) for c in charts])
        return
    folder.mkdir(exist_ok=False,parents=True)
    ds,high,low,*_ = prepare(name,1)
    ds.high,ds.low = high,low
    ck = read('originP1',name,'diffusion',seed,1)
    start = load(name,checkpoint(name,seed),device)
    net = network('joinDiff',name,seed,'difference',device)
    if (digest(ds.high)!=fit['observations'] or net.moe.n_experts!=8
            or net.data_seed!=1 or start.data_seed!=1):
        raise ValueError('Changed observations, projection or K')
    _,labels,screen = targets(net,ds.high.contiguous().to(device),fallback=.25)
    table(folder/'screen.csv',screen)
    print(name,seed,'remaining charts with conflicts',len(labels),flush=True)
    model = calibrated(ds,ck,start,net,1,seed,device,timed=True)
    draws = sample_rows(ds,model,1,seed,'restart',device,timed=True)
    table(folder/'samples.csv',[dict(r,name=name,policy='timed') for r in draws])
    x = points(name,'scan',256)
    table(folder/'reconstruction.csv',
          [dict(r,name=name,seed=seed,arm='restart',observations=digest(x),n=len(x))
           for r in reconstruction(net.cpu().double(),x)])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--name',required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--geometry',action='store_true')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
