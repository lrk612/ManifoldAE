"""Keep the whole chronological KS validation and test suffix for an extra check."""
import argparse
from pathlib import Path

import torch

from pilot import OUT,ROOT
from connected_fit import inputs
from coverage_probe import checkpoint,pde
from transition_check import transition_check
from held_pairs import check
from graph_limit import limits,trajectory
from path_audit import audit
from verify import encode
from report import table


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag/'suffix.csv'
    if dest.exists():
        raise FileExistsError(dest)
    model,_,x,scale,_,tracks = inputs(cfg)
    data = pde.load_data('ks')
    stats = checkpoint(cfg.source/'log/ks/x64_z64/seed1/normalization.pth')
    val = (data['val']-stats['center'])/stats['scale']
    if not torch.equal(tracks.cpu(),(data['test']-stats['center'])/stats['scale']):
        raise ValueError('Normalization mismatch.')
    # The two splits are consecutive pieces of the same trajectory.
    suffix = torch.cat((val,tracks.cpu()),1).double()
    points,edges = trajectory(suffix)
    x = x.double()
    rows = []
    reference = None
    for seed in range(1,6):
        folder = OUT/cfg.tag/('ks' if seed==1 else f's{seed}')
        model.float().load_state_dict(checkpoint(folder/'clean/ks.pth')['model'])
        model.double()
        h = encode(model,points)
        logits = model.moe.gate(h)
        if reference is None:
            reference = logits
            full = torch.cat([x,points])
            scores = model.moe.gate(encode(model,full))
            paths = audit(full.numpy(),scores.numpy(),degrees=(8,32))
            table(dest.with_name('suffix_paths.csv'),paths)
        elif not torch.equal(logits,reference):
            raise ValueError('Gate changed.')
        y = torch.stack([model.autoencoder.decode(a(h)[0]) for a in model.moe.experts],1)
        error = (y-points[:,None]).square().mean(2).sqrt()*scale
        hard = y[torch.arange(len(h)),logits.argmax(1)]
        soft = (logits.softmax(1)[...,None]*y).sum(1)
        row = dict(seed=seed,hard=float((hard-points).square().mean().sqrt()*scale),
                   soft=float((soft-points).square().mean().sqrt()*scale))
        row.update(limits(error,logits.argmax(1),edges))
        row.update(transition_check(model,suffix,scale))
        checks = list(check(model,x,points))
        row['test_active'] = sum(r['test_support']>0 for r in checks)
        for k in ('train_errors','test_errors','train_bad','test_bad','cross_bad',
                  'train_pairs','test_pairs','cross_pairs'):
            row[k] = sum(r[k] for r in checks)
        for k in ('train_rho','test_rho','cross_rho'):
            row[k] = max(r[k] or 0. for r in checks)
        print(seed,row['actual_bad'],row['test_bad'],row['cross_bad'],flush=True)
        rows.append(row)
    table(dest,rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--source',type=Path,default=ROOT)
    p.set_defaults(start='fitF/ks/grow',name='ks',device='cpu')
    torch.set_num_threads(1)
    run(p.parse_args())
