"""All-pair residual bounds and ordered transitions for fixed two-dimensional charts."""
import argparse

import torch

from pilot import OUT
from coverage_probe import checkpoint
from domain_bound import build
from domain_noise import load
from report import table
from step_overlap import overlap
from tangent_eval import DeviceEncoder
from topology import _mesh,ManifoldDataset
from verify import evaluate


@torch.no_grad()
def run(cfg):
    state = checkpoint(OUT/cfg.tag/'model.pth')
    name = state['name']
    path = OUT/cfg.dest/'compatibility.csv'
    if path.exists():
        raise FileExistsError(path)
    raw = _mesh(name,96)[0]
    pr = ManifoldDataset(name,high_dim=64,seed=1).projection_matrix
    x = torch.from_numpy(raw@pr.T)
    results = []
    for method,fn,src in [('base',load,OUT/cfg.control/'0'),('ring',load,OUT/cfg.saved/'0.35'),
                          ('bound',build,OUT/cfg.saved/'0.35')]:
        model = fn(torch.nn.Identity(),state,src,'cpu').double()
        model.autoencoder.enc = DeviceEncoder(model.autoencoder.enc,cfg.device)
        summary = evaluate(model,x)
        checks = overlap(model,x)
        results.append(dict(name=name,seed=state['seed'],mode=method,**summary,**checks))
        print(name,state['seed'],method,summary['max_secant'],checks['outside'],
              checks['ordered_triples'],checks['triple_c1_max'],flush=True)
    table(path,results)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('saved')
    p.add_argument('control')
    p.add_argument('dest')
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args())
