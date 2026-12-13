"""Check the decoder changes on independent analytic test meshes."""
import argparse
import copy

import torch

from pilot import OUT,SHAPES,load,prepare
import lift_eval
import slope_model
from report import table
import step_mesh
from step_overlap import overlap
from topology import _mesh,ManifoldDataset
from verify import evaluate


@torch.no_grad()
def compatibility(name,cfg,builder):
    dest = OUT/cfg.tag/name/'overlap.csv'
    if dest.exists():
        raise FileExistsError(dest)
    start = 'matched12/refine0' if cfg.seed==1 else f'cross{cfg.seed}'
    net = load(name,start,cfg.device).eval().requires_grad_(False)
    models,_ = builder(net,prepare(name,cfg.seed)[1].to(cfg.device))
    mesh = _mesh(name,96**2 if name=='circle' else 96)[0]
    pr = ManifoldDataset(name,high_dim=64,seed=cfg.seed).projection_matrix
    x = torch.from_numpy(mesh@pr.T)
    rows = []
    for tag,model in models.items():
        work = copy.deepcopy(model).cpu().double()
        rows.append(dict(name=name,seed=cfg.seed,tag=tag,**evaluate(work,x),**overlap(work,x)))
    table(dest,rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('names',nargs='+',choices=SHAPES)
    p.add_argument('--device',default='cuda')
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--slope',action='store_true')
    cfg = p.parse_args()
    torch.set_num_threads(1)
    builder = slope_model.build if cfg.slope else lift_eval.build
    for name in cfg.names:
        step_mesh.run(name,cfg.tag,cfg.device,cfg.seed,builder)
        compatibility(name,cfg,builder)
