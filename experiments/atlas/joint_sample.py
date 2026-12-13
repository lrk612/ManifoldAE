"""Sample the jointly trained models with their learned gate and the original Euler protocol."""
import argparse
from pathlib import Path

import torch

from pilot import ROOT, OUT
from flow_test import run as flow
from coverage_probe import fields, checkpoint
from pde_transfer import even
from pde.evaluate import sample, SAMPLES, generation_distance
from report import table


@torch.no_grad()
def run(cfg):
    folder = OUT/cfg.tag
    dest = folder/'samples.csv'
    if dest.exists():
        raise FileExistsError(dest)
    tags = sorted(p.parent.name for p in folder.glob(f'n*/{cfg.name}.pth'))
    if not tags:
        raise FileNotFoundError(folder)
    if cfg.name=='lorenz':
        flow([cfg.start]+[f'{cfg.tag}/{k}' for k in tags],cfg.device,dest)
        return
    tracks,scale,models = fields('ks',cfg,(cfg.start,))
    ts = checkpoint(OUT/'pde_transfer'/cfg.start/'ks_refined.pth')['ts']
    net = models[cfg.start].to(cfg.device).eval()
    truth = even(even(tracks.flatten(0,1),1000),SAMPLES)
    noise = torch.randn(truth.shape,generator=torch.Generator().manual_seed(20261129)).to(cfg.device)
    rows = []
    for tag in ['base']+tags:
        if tag!='base':
            net.load_state_dict(checkpoint(folder/tag/'ks.pth')['model'])
        row = dict(tag=tag)
        for key,hard in [('soft_w1',False),('hard_w1',True)]:
            pred,_ = sample(net,noise,ts,hard)
            row[key] = generation_distance(truth,pred)*scale
        rows.append(row)
    table(dest,rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('ks','lorenz'))
    p.add_argument('tag')
    p.add_argument('start')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args())
