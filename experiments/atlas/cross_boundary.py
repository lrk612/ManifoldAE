"""Compare discrete-time handoffs with roots of the same fixed neural gate."""
import argparse
import math

import torch

from cross_flow_eval import ARMS_FLOW, heldout, model
from chart_boundary import probe
from origin_fit import digest
from pilot import OUT, prepare
from report import table


def audit(tag,source,seed):
    dest = OUT/tag/f'boundary_{seed}.csv'
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True,parents=True)
    ds,x,_,ts,_ = prepare('lorenz',1)
    radius = (x-x.mean(0)).square().sum(1).mean().sqrt().item()
    tracks = heldout(ds).double()
    networks = {}
    for arm in (('v7',) if seed==1 else ARMS_FLOW):
        net,_ = model(source,arm,seed,ts)
        if seed!=1:
            net = net.atlas
            net.autoencoder = net.autoencoder.backbone
        networks['base' if arm in ('v7','start') else arm] = net.double()
    result = []
    for row in probe(networks,tracks,math.sqrt(x.size(1))/radius):
        arm = row.pop('tag')
        if arm=='base':
            arm = 'v7' if seed==1 else 'start'
        result.append(dict(seed=seed,arm=arm,tracks=digest(tracks),radius=radius,**row))
    table(dest,result)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('--seed',type=int,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    audit(args.tag,args.source,args.seed)
