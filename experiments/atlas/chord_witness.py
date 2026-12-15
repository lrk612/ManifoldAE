"""Replay the missed split on both diagnostic and independently held-out trajectories."""
import argparse

import torch

from chord_base import dataset
from chord_train import model
from flow_test import heldout
from join_collision import Lorenz
from origin_fit import digest
from pilot import OUT
from report import table
from sector_contact import contacts,roots,top
from sector_rescue import dense
from sector_split_eval import band,readout


def scan(net,tracks,unit,prior=None):
    pts = tracks.flatten(0,1)
    h,s,_,_ = readout(net,pts,unit)
    hits = []
    for k in range(net.moe.n_experts):
        m = band(s)[:,k].view(tracks.shape[:2])
        path,frame = torch.where(m[:,:-1]&m[:,1:])
        ids = path*tracks.size(1)+frame
        found = top(contacts(net,k,h,tracks,ids,unit)[1])
        extra = set()
        if prior is not None:
            old = prior[k][0]
            keys = sorted(old.keys()-found.keys())
            if keys:
                start = tracks.new_tensor([[old[key][a] for a in 'uv'] for key in keys])
                for pair,r in roots(net,k,tracks,torch.tensor(keys),start,unit):
                    if r['both_top']:
                        extra.add(pair)
                        found[pair] = r
        hits.append((found,extra))
    return hits


@torch.no_grad()
def run(tag,root,test_seed):
    dest = OUT/tag/f'{test_seed}_witness.csv'
    if dest.exists():
        raise FileExistsError(dest)
    d,seed = 452002,17
    ds = dataset(d)
    radius = float((ds.high-ds.high.mean(0)).square().sum(1).mean().sqrt())
    tracks = heldout(ds,test_seed).double()
    oracle = Lorenz(ds,tracks,test_seed)
    models = {a:model(root,d,seed,'diffusion',a).double() for a in ('difference','residual','axis','quarter')}
    base = models['residual']
    if base.moe.n_experts!=8:
        raise ValueError('Expected no original splits')
    ref = scan(models['difference'],tracks,1/radius)
    records = []
    for k,(hits,extra) in enumerate(scan(base,tracks,1/radius,ref)):
        for pair,r in sorted(hits.items()):
            if r['distance']<=.10:
                continue
            x,dist,decoded = dense(base,k,oracle,{pair:r},1/radius)
            key = dict(data_seed=d,seed=seed,test_seed=test_seed,expert=k,
                       first=pair[0],second=pair[1],retry=int(pair in extra),
                       hermite=r['distance'],confirmed=int(len(x)==1))
            if not len(x):
                records.append(dict(**key,arm='unconfirmed',point='',distance='',decoded='',
                                    src='',dst='',shared='',left='',right='',isolated=''))
                continue
            x = x[0]
            for name,net in models.items():
                _,scores,errors,_ = readout(net,x,1/radius)
                left,right = scores.argmax(1).tolist()
                a,b = float(errors[0,left]),float(errors[1,right])
                shared = bool(band(scores).all(0).any())
                ok = left!=right and not shared and max(a,b)<.05
                records.append(dict(**key,arm=name,point=digest(x),distance=float(dist[0]),
                                    decoded=float(decoded[0]),src=left,dst=right,shared=int(shared),
                                    left=a,right=b,isolated=int(ok)))
    dest.parent.mkdir(exist_ok=True,parents=True)
    table(dest,records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('root')
    p.add_argument('--test-seed',type=int,required=True)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
