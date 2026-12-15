"""Screen near collapses on the training set before fitting new branches."""
import argparse
from pathlib import Path

import torch

from chord_base import dataset
from chord_train import model
from cross_derivative import feature
from join_train import network
from origin_fit import digest
from pilot import OUT,SHAPES,prepare
from report import table
from sector_train import matrices


def screen(p,y,scale):
    """Directional retention of large secants, relative to the identity."""
    q,_,c = matrices(p,y)
    keep = torch.triu(q>.01*scale,diagonal=1)
    slope = (q+c)[keep]/q[keep]
    return dict(points=len(p),pairs=len(slope),lowest=float(slope.min()) if len(slope) else '',
                reversed=int((slope<=0).sum()),quarter=int((slope<=.25).sum()),
                half=int((slope<=.5).sum()))


@torch.no_grad()
def measure(net,x,**meta):
    h = feature(net,x)
    s = net.moe.gate(h)
    radius2 = (x-x.mean(0)).square().sum(1).mean()
    mask = s>s.amax(1,keepdim=True)-.5
    for j,expert in enumerate(net.moe.experts):
        take = mask[:,j]
        y = net.autoencoder.decode(expert(h[take])[0])
        yield dict(**meta,observations=digest(x),expert=j,**screen(x[take],y,radius2))


def run(tag,root,data,device):
    target = OUT/tag/'screen.csv'
    if target.exists():
        raise FileExistsError(target)
    records = []
    for d in (1,452001,452002):
        x = dataset(d).high.to(device).contiguous()
        for seed in (11,17,23):
            for mode in ('diffusion','clean'):
                net = model(root,d,seed,mode,'difference',device)
                records.extend(measure(net,x,name='lorenz',data_seed=d,seed=seed,mode=mode))
    from join_ks import models,inputs
    for name in (*SHAPES,'ks'):
        for seed in ((11,17,23) if name=='ks' else (11,17,23,29)):
            if name=='ks':
                batch = models('joinKS',data,seed,'diffusion',device,extra='joinKSExtra')
                net = next(net for arm,net,*_ in batch if arm=='difference')
                x = inputs(data)[0]
            else:
                net = network('joinDiff',name,seed,'difference',device)
                x = prepare(name,net.data_seed)[1]
            records.extend(measure(net,x.to(device).contiguous(),name=name,data_seed=31 if seed==29 else 1,
                                   seed=seed,mode='diffusion'))
    target.parent.mkdir(exist_ok=True,parents=True)
    table(target,records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('root')
    p.add_argument('--data',type=Path,default=Path('../..'))
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
