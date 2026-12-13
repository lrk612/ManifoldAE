"""Localize Lorenz failures by held-out trajectory without joining temporal edges."""
import argparse
import copy
from pathlib import Path

import torch
from scipy.spatial import cKDTree

from pilot import OUT,ROOT
from burst_profile import neighbours
from connected_fit import inputs
from flow_test import heldout
from manifolds.lorenz import generate_training_data
from report import table
from verify import encode


@torch.no_grad()
def incidence(net,x,tracks):
    # One test cloud per seed. Include pairs between distinct test trajectories.
    p = torch.cat([x,tracks.flatten(0,1)])
    h = torch.cat([encode(net,v) for v in p.split(512)])
    g = net.moe.gate(h)
    support = g.amax(1,keepdim=True)-g<.5
    count = torch.zeros(len(p)-len(x),2,device=x.device,dtype=torch.long)
    for k,expert in enumerate(net.moe.experts):
        use = support[:,k]
        test = use[len(x):]
        if test.any():
            q = p[use]
            r = net.autoencoder.decode(expert(h[use])[0])-q
            if not torch.isfinite(r).all():
                raise ValueError('Nonfinite residual.')
            count[test] += neighbours(q,r,int(use[:len(x)].sum()))
    if int(count[:,1].sum())%2:
        raise ValueError('Each test pair must have two endpoints.')
    return count.unflatten(0,tracks.shape[:2])


def distances(d,key):
    return {key+'_rms':float((d**2).mean()**.5),key+'_max':float(d.max()),
            key+'_far':int((d>.05).sum())}


@torch.no_grad()
def profile(net,x,full,tracks,scale):
    count = incidence(copy.deepcopy(net).double(),x.double(),tracks.double())
    # Both reference sets use 64-D observations and the same fitted-pool radius.
    radius = float((x.double()-x.double().mean(0)).square().sum(1).mean().sqrt())
    points = tracks.cpu().double().numpy()
    fitted = cKDTree(x.cpu().numpy()).query(points)[0]/radius
    dense = cKDTree(full.cpu().numpy()).query(points)[0]/radius
    if (dense>fitted+1.e-8).any():
        raise ValueError('The 5,000-point pool must come from the original training frames.')

    # Match the float32 point and switch checks in joint_eval.
    errors,owners = [],[]
    for pts in tracks.flatten(0,1).split(512):
        h = encode(net,pts)
        f,g = net.moe.expert_outputs(h)
        decoded = net.autoencoder.decode(f.flatten(0,1)).unflatten(0,g.shape)
        errors.append((decoded-pts[:,None]).square().mean(2).sqrt()*scale)
        owners.append(net.moe.gate(h).argmax(1))
    err = torch.cat(errors).unflatten(0,tracks.shape[:2])
    owner = torch.cat(owners).unflatten(0,tracks.shape[:2])
    if not torch.isfinite(err).all():
        raise ValueError('Nonfinite reconstruction error.')
    rows = []
    for i,(r,k) in enumerate(zip(err,owner)):
        cross,test = count[i].unbind(1)
        hard = r.gather(1,k[:,None]).flatten()
        switch = k[:-1]!=k[1:]
        ends = torch.stack([k[:-1],k[1:]],1)
        worst = torch.maximum(r[:-1],r[1:]).gather(1,ends).amax(1)
        # Compare the first and last quarters without inferring a transient label.
        q = max(1,len(k)//4)
        rows.append(dict(track=i,n=len(k),**distances(fitted[i],'train5000'),
                         **distances(dense[i],'train32000'),
                         first_far=int((dense[i,:q]>.05).sum()),last_far=int((dense[i,-q:]>.05).sum()),
                         hard=float(hard.square().mean().sqrt()),owner_bad=int((hard>.05).sum()),
                         no_expert=int((r.amin(1)>.05).sum()),switches=int(switch.sum()),
                         fail=int((switch&(worst>.05)).sum()),test_incidence=int(test.sum()),
                         cross_incidence=int(cross.sum()),test_sites=int((test>0).sum()),
                         cross_sites=int((cross>0).sum()),either=int((test+cross>0).sum())))
    return rows


def run(cfg):
    dest = OUT/cfg.tag/'tracks.csv'
    if dest.exists():
        raise FileExistsError(dest)
    net,_,x,scale,_,ds = inputs(cfg)
    full = generate_training_data()['train'].flatten(0,1)
    if x.shape!=(5000,64) or full.shape!=(32000,64):
        raise ValueError('Unexpected Lorenz training split.')
    rows = []
    for seed in (20261219,20261220):
        tracks = heldout(ds,seed).to(cfg.device)
        batch = profile(net,x,full,tracks,scale)
        rows.extend(dict(tag=cfg.start,K=net.moe.n_experts,seed=seed,**r) for r in batch)
        print(seed,'test pairs',sum(r['test_incidence'] for r in batch)//2,
              'cross pairs',sum(r['cross_incidence'] for r in batch),flush=True)
    dest.parent.mkdir(parents=True,exist_ok=True)
    table(dest,rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('start')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    p.set_defaults(name='lorenz')
    torch.set_num_threads(1)
    run(p.parse_args())
