"""Estimate bounded coordinate and observation shifts on training points only."""
import argparse
from pathlib import Path

import torch

from bounded_shift import compare
import direction_mesh
from observed_step import variants
from observed_transfer import make,periodic
from pilot import ROOT
import return_tracks
import scale_data
import step_field
import step_series


@torch.no_grad()
def trajectories(cfg,models,x):
    tracks = scale_data.training(cfg,x,tracks_only=True)
    train = torch.unique(torch.cat([v.flatten(0,1) for v in tracks]),dim=0).to(x)
    return compare(models['base'],train)


def mesh(net,x):
    ref = variants(net,x)[0]['raw_safe']
    return compare(ref,x)


def transfer():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('names',nargs='+',choices=(*step_series.GROUP,'lo','cylinder','fhn_stable'))
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    cfg = p.parse_args()
    torch.set_num_threads(1)
    for name in cfg.names:
        print(name,flush=True)
        if name in step_series.GROUP:
            step_series.run(name,cfg,update=make,builder=compare)
        else:
            loader = periodic if name=='fhn_stable' else step_field.field_inputs
            step_field.run(name,cfg,load=loader,update=make,builder=compare)


if __name__=='__main__':
    import sys
    study = sys.argv.pop(1)
    if study=='mesh':
        direction_mesh.main(mesh)
    elif study=='transfer':
        transfer()
    elif study=='tracks':
        return_tracks.main(trajectories)
    else:
        raise ValueError('Expected mesh, transfer or tracks.')
