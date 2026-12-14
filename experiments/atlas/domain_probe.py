"""Fixed-chart ablation for the curvature of the encoder activations."""
import argparse
from pathlib import Path

import torch

from pilot import OUT,ROOT
from coverage_probe import checkpoint
from domain_readout import training,solve
from domain_repair import model
from domain_sign import diagnose
from pair_eval import groups,summarize
from report import table
from tangent_direct import data


@torch.no_grad()
def run(cfg):
    state = checkpoint(OUT/cfg.tag/'model.pth')
    cfg.name = state['name']
    dest = OUT/cfg.dest
    dest.mkdir(exist_ok=False,parents=True)
    early,p = data(cfg)
    seq,factor = groups(cfg,p)
    test = seq['test'].to(p.a)
    for beta in cfg.beta:
        path = dest/f'{beta:g}'
        path.mkdir()
        net = model(early.float(),state,cfg.device)
        # Fit the same common inverse as for the original activation.
        net.autoencoder.enc = net.autoencoder.enc.enc
        for e in net.moe.experts:
            e.encoder[1].beta = beta
        net.autoencoder.dec.readout = solve(*training(net,p,state,path),'core')
        item = summarize(net,test,factor,False)
        table(path/'scores.csv',[item])
        items = diagnose(net.double(),cfg.name,cfg.grid)
        table(path/'sign.csv',items)
        print(cfg.name,beta,'Hard',item['hard'],'Soft',item['soft'],'fail',item['U_bad'],
              'min',min(float(r['smallest']) for r in items),
              'PL',[(r['domain'],r['expert'],r['folds'],r['reverse'])
                    for r in items if not r['pl_pass'] or r['reverse']],flush=True)


if __name__=='__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('tag')
    args.add_argument('dest')
    args.add_argument('--beta',type=float,nargs='+',default=[4.,3.,2.,1.])
    args.add_argument('--source',type=Path,default=ROOT)
    args.add_argument('--device',default='cuda')
    args.add_argument('--grid',type=int,default=192)
    torch.set_num_threads(1)
    run(args.parse_args())
