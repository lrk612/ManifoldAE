"""Use only training observations to attempt a local triangulation at several scales."""
from pathlib import Path
import argparse

import torch

from pilot import ROOT, OUT, prepare, load
from connected_fit import inputs
from observed_mesh import inspect
from report import table


def run(cfg):
    path = OUT/cfg.tag
    path.mkdir(exist_ok=True,parents=True)
    dest = path/f'{cfg.name}.csv'
    if dest.exists():
        raise FileExistsError(dest)
    if cfg.name in ('ks','lorenz'):
        net,_,x,*_ = inputs(cfg)
    else:
        net = load(cfg.name,cfg.start)
        x = prepare(cfg.name,net.data_seed)[1]
    rows = inspect(net.double().eval(),x.double(),cfg.degrees)
    for row in rows:
        row.update(name=cfg.name,tag=cfg.start,K=net.moe.n_experts)
    table(dest,rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=['sphere','torus','mobius','klein','ks','lorenz'])
    p.add_argument('tag')
    p.add_argument('start')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--degrees',type=int,nargs='+',default=[8,16,32])
    p.set_defaults(device='cpu')
    torch.set_num_threads(1)
    run(p.parse_args())
