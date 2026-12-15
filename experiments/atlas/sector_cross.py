"""Apply both pretrained chart systems to the exact same physical pairs."""
import argparse

import torch

from flow_test import heldout
from join_collision import Lorenz
from pilot import OUT,prepare
from report import table
from sector_audit import model
from sector_contact import contacts,top
from sector_rescue import dense,alternatives
from sector_split_eval import band,readout


def outcome(net,x,unit):
    _,s,err,_ = readout(net,x.flatten(0,1),unit)
    shape = len(x),2,s.size(1)
    status = alternatives(err.view(shape),band(s).view(shape),0)
    labels = s.argmax(1)
    different = labels[::2]!=labels[1::2]
    correct = (err.gather(1,labels[:,None])<=.05).view(-1,2).all(1)
    return {k:status[k] for k in ('distinct','band','missing')} | dict(
        both_top=correct,different=different,delivered=different&correct)


@torch.no_grad()
def run(tag,seed):
    path = OUT/tag/f'lorenz_{seed}_cross.csv'
    if path.exists():
        raise FileExistsError(path)
    ds,x,*_ = prepare('lorenz',1)
    unit = 1/float((x-x.mean(0)).square().sum(1).mean().sqrt())
    tracks = heldout(ds).double()
    oracle = Lorenz(ds,tracks)
    nets = {mode:model('',seed,'difference',mode=='clean').double().eval()
            for mode in ('diffusion','clean')}
    data = []
    for source,net in nets.items():
        h,s,*_ = readout(net,tracks.flatten(0,1),unit)
        valid = band(s).unflatten(0,tracks.shape[:2])
        for k in range(valid.size(-1)):
            a,t = torch.where(valid[:,:-1,k]&valid[:,1:,k])
            _,hits = contacts(net,k,h,tracks,a*tracks.size(1)+t,unit)
            if not top(hits):
                continue
            pts,dist,dec = dense(net,k,oracle,top(hits),unit)
            keep = dist-dec>.1
            if not keep.any():
                continue
            outcomes = [outcome(n,pts[keep],unit) for n in nets.values()]
            for metric,first in outcomes[0].items():
                second = outcomes[1][metric]
                data.append(dict(seed=seed,source=source,expert=k,metric=metric,n=len(first),
                                 diffusion=int(first.sum()),clean=int(second.sum()),
                                 both=int((first&second).sum()),neither=int((~first&~second).sum())))
        print(seed,source,len(data),flush=True)
    path.parent.mkdir(parents=True,exist_ok=True)
    table(path,data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--seed',type=int,required=True)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
