"""Measure projections and coordinate orientation with one fixed training-only rule."""
import argparse
from pathlib import Path

import torch

from pilot import OUT,ROOT
from coverage_probe import checkpoint
from domain_frame import Endpoint
import domain_frame
import domain_ring
from domain_readout import training,solve
from domain_eval import mesh
from domain_sign import diagnose
from pair_eval import groups
from report import table
from tangent_direct import data,restore
from tangent_eval import scores


def model(early,state,device):
    net = restore(early,state).to(device)
    enc = net.autoencoder.enc
    enc.enc = Endpoint(enc.enc,enc.radius)
    return net


@torch.no_grad()
def run(cfg):
    state = checkpoint(OUT/cfg.tag/'model.pth')
    if state['d']!=2 or state['field']!='ambient':
        raise ValueError('Run this ablation on the ambient surface fits.')
    dest = OUT/cfg.dest
    dest.mkdir(exist_ok=False,parents=True)
    cfg.name = state['name']
    early,p = data(cfg)
    seq,factor = groups(cfg,p)
    for strength in cfg.strength:
        path = dest/f'{strength:g}'
        path.mkdir()
        net = model(early.float(),state,cfg.device)
        base = net.autoencoder
        x = base.coordinates(p.raw)
        if strength:
            if cfg.ring:
                report = domain_ring.repair(net.moe,x,strength,cfg.ridge)
            else:
                report = domain_frame.repair(net.moe,x,strength)
            print('orientation',strength,[(r['expert'],r['conflicts'],r['before'],r['after'],
                  round(r['min_after'],3),round(r['move'],3)) for r in report],flush=True)
            table(path/'fit.csv',report)
        # Preserve the trained time calibration, replacing only its input at low noise.
        clean = restore(early,state,False).to(cfg.device)
        clean.moe.load_state_dict(net.moe.state_dict())
        clean.autoencoder.enc = Endpoint(clean.autoencoder.enc,base.radius)
        args = training(clean,p,state,path)
        base.dec.readout = solve(*args,'core')
        del clean
        torch.save(dict(moe=net.moe.state_dict(),readout=base.dec.readout),path/'update.pth')
        scores(net,seq,factor,cfg.name,path)
        net.double()
        items = diagnose(net,cfg.name,cfg.grid)
        table(path/'sign.csv',items)
        print(cfg.name,'PL',strength,[(r['domain'],r['expert'],r['folds'],r['reverse'])
                                      for r in items if not r['pl_pass'] or r['reverse']],flush=True)
        row = mesh(net,p,cfg.name,cfg.device)
        table(path/'mesh.csv',[row])
        print('mesh',strength,row['domain_bad'],row['soft_bad'],row['both_ok'],
              row['gap_max'],row['transition_c1_max'],flush=True)
        del net


if __name__=='__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('tag')
    args.add_argument('dest')
    args.add_argument('--strength',type=float,nargs='+',default=[0.,.35,.65])
    args.add_argument('--source',type=Path,default=ROOT)
    args.add_argument('--device',default='cuda')
    args.add_argument('--ridge',type=float,default=0.)
    args.add_argument('--ring',action='store_true')
    args.add_argument('--grid',type=int,default=192)
    torch.set_num_threads(1)
    run(args.parse_args())
