"""Measure whether the training constraint penalizes an exact reconstruction."""
import argparse
import copy
from pathlib import Path

import torch

from arc_search import pack
from braid_fit import branch
from connected_fit import inputs
from corridor_eval import restore
from direction_mesh import inputs as analytic
from hinge_fit import deficit
from hinge_room import bound
from pilot import OUT,ROOT,SHAPES
from ramp_band import deficits,pairs
from report import table
from scale_data import training
from verify import encode


@torch.no_grad()
def record(net,x):
    h = encode(net,x)
    scores = net.moe.gate(h)
    i,k = pairs(scores)
    before = deficits(scores[i],k).amax(1)
    y = torch.cat([branch(net,h[a],b[:,0]) for a,b in zip(i.split(512),k.split(512))])
    after = torch.cat([deficit(net,v,j) for v,j in zip(y.split(512),k.split(512))])
    if not len(i) or not torch.isfinite(after).all() or (before>=.5).any():
        raise ValueError('Expected finite examples from the open overlap.')
    return dict(n=len(i),identity=int((before>.25).sum()),identity_loss=float((before-.25).relu().mean()),
                fixed=int((after>.25).sum()),room=int((after>bound(before,.5)).sum()),
                equal=int((after>before).sum()),outside=int((after>=.5).sum()))


def collect(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    rows = []
    for c,name,group in [('ks','ks','ks'),('l8','lorenz','3'),('l23','lorenz','1')]:
        ref = copy.copy(cfg)
        ref.name,ref.start,ref.models = name,f'jointE/{group}/n8',cfg.reference+'/'+c
        base,_,x,_,_,_ = inputs(ref)
        net = restore(ref,base,'band')
        _,_,data = pack([p.to(x.device,torch.double) for p in training(ref,x,tracks_only=True)])
        rows.append(dict(case=c,seed=1,**record(net,data[0].float())))
    for seed in (1,4,5):
        for name in SHAPES:
            net,x,_,_,_ = analytic(name,cfg.device,seed)
            state = torch.load(OUT/cfg.mesh/str(seed)/name/'band.pth',map_location='cpu',weights_only=True)
            if len(state)!=len(net.moe.experts):
                raise ValueError('Different decoder count.')
            for e,v in zip(net.moe.experts,state):
                e.decoder.load_state_dict(v)
            rows.append(dict(case=name,seed=seed,**record(net,x)))
    table(dest/'identity.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--mesh',default='studyVY')
    p.add_argument('--reference',default='studyVA')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    collect(p.parse_args())
