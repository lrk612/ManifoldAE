"""Check the low-noise endpoint with the same random diffusion inputs as its parent."""
from domain_repair import model
import argparse
from pathlib import Path

import torch

from pilot import OUT,ROOT
from compact_test import paired
from coverage_probe import checkpoint
from domain_sign import diagnose
from pair_eval import groups,samples
from report import table,rows
from tangent_direct import data
from tangent_eval import explicit


@torch.no_grad()
def run(cfg):
    state = checkpoint(OUT/cfg.tag/'model.pth')
    cfg.name = state['name']
    early,p = data(cfg)
    seq,factor = groups(cfg,p)
    x = seq['test'].to(p.a)
    small = x[torch.linspace(0,len(x)-1,512,device=x.device).long()]
    for strength in cfg.strength:
        folder = OUT/cfg.dest/f'{strength:g}'
        path = folder/'sample.csv'
        if path.exists():
            raise FileExistsError(path)
        net = model(early.float(),state,cfg.device)
        update = checkpoint(folder/'update.pth')
        net.moe.load_state_dict(update['moe'])
        net.autoencoder.dec.readout = update['readout'].to(x.device)
        # Compare the same clean encoding. Only disable the learned time correction.
        uncalibrated = model(early,state,cfg.device)
        uncalibrated.load_state_dict(net.state_dict())
        uncalibrated.autoencoder.enc = uncalibrated.autoencoder.enc.enc
        before,after = paired(uncalibrated,net,small,factor)
        diff = explicit(net,x[:64],.8)
        restored = torch.cat([net(.99*b,b.new_full((len(b),1),.99),hard=True)[0]
                              for b in x.split(64)])
        err = float((restored-x).square().mean().sqrt()*factor)
        expected = float(rows(folder/'scores.csv')[0]['hard'])
        if abs(err-expected)>1.e-6:
            raise ArithmeticError('Restoration changed clean error.')
        item = dict(restored=err,noisy_check=diff,v_before=before,v_after=after,
                    **samples(net,cfg,p,x,factor))
        table(path,[item])
        print(cfg.name,strength,'Hard',err,'v',after,'Soft W1',item['soft_w1'],flush=True)
        if cfg.grid:
            cells = diagnose(net.double(),cfg.name,cfg.grid)
            table(folder/f'sign{cfg.grid}.csv',cells)
            print('refined',strength,[(r['domain'],r['expert'],r['folds'],r['reverse'])
                                      for r in cells if not r['pl_pass'] or r['reverse']],flush=True)


if __name__=='__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('tag')
    args.add_argument('dest')
    args.add_argument('--strength',type=float,nargs='+',default=[0.,.35,.65])
    args.add_argument('--source',type=Path,default=ROOT)
    args.add_argument('--device',default='cuda')
    args.add_argument('--grid',type=int,default=0)
    torch.set_num_threads(1)
    run(args.parse_args())
