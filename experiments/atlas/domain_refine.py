"""Independent dense mesh audit of the bounded correction across training seeds."""
import argparse
import torch

from pilot import OUT
from coverage_probe import checkpoint
from domain_bound import build
from domain_sign import diagnose
from report import table


@torch.no_grad()
def run(cfg):
    state = checkpoint(OUT/cfg.tag/'model.pth')
    path = OUT/cfg.saved/'0.35'
    dest = OUT/cfg.dest/f'sign{cfg.grid}.csv'
    if dest.exists():
        raise FileExistsError(dest)
    net = build(torch.nn.Identity(),state,path,cfg.device).double()
    results = diagnose(net,state['name'],cfg.grid)
    table(dest,results)
    print(cfg.tag,[(r['domain'],r['expert'],r['reverse'],r['folds'])
                   for r in results if r['reverse'] or not r['pl_pass']],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('saved')
    p.add_argument('dest')
    p.add_argument('--device',default='cuda')
    p.add_argument('--grid',type=int,default=384)
    torch.set_num_threads(1)
    run(p.parse_args())
