"""Where in unseen KS perturbation runs do candidate chart checks fail?"""
import argparse
import copy
from pathlib import Path

import torch

from pilot import ROOT,OUT
from connected_fit import inputs
from coverage_probe import checkpoint
from chord_check import splits
from report import table
from verify import encode


def neighbours(points,residual,cut,block=256):
    """Count test/test incidences at both endpoints, cross pairs at the test end."""
    counts = []
    for q in range(cut,len(points),block):
        def dist(arr):
            return torch.cdist(arr[q:q+block],arr,compute_mode='donot_use_mm_for_euclid_dist')
        dx = dist(points)
        bad = (dist(residual)>=dx)&(dx>1.e-12)
        counts.append(torch.stack([bad[:,:cut].sum(1),bad[:,cut:].sum(1)],1))
    return torch.cat(counts)


@torch.no_grad()
def profile(net,x,tracks,scale):
    p = torch.cat([x,tracks.flatten(0,1)])
    radius = (x-x.mean(0)).square().sum(1).mean().sqrt()
    h = torch.cat([encode(net,v) for v in p.split(512)])
    gate = net.moe.gate(h)
    mask = gate.amax(1,keepdim=True)-gate<.5
    count = torch.zeros((len(p)-len(x),2),device=p.device,dtype=torch.long)
    errors = []
    for k,expert in enumerate(net.moe.experts):
        r = net.autoencoder.decode(expert(h)[0])-p
        errors.append(r[len(x):].square().mean(1).sqrt()*scale)
        use = mask[:,k]
        test = use[len(x):]
        if test.any():
            count[test] += neighbours(p[use],r[use],int(use[:len(x)].sum()))
    err = torch.stack(errors,1)
    owner = gate[len(x):].argmax(1)
    hard = err.gather(1,owner[:,None]).view(tracks.shape[:2])
    train_dist = torch.cat([torch.cdist(y,x,compute_mode='donot_use_mm_for_euclid_dist').amin(1)
                            for y in p[len(x):].split(256)])/radius
    by_time = lambda y:y.reshape(tracks.shape[:2])
    a,b = (by_time(c) for c in count.unbind(1))
    common = by_time(err.amin(1))
    for t,v in enumerate(by_time(train_dist).T):
        yield dict(step=t,n=len(tracks),nearest=float(v.square().mean().sqrt()),
                   hard=float(hard[:,t].square().mean().sqrt()),
                   best=float(common[:,t].square().mean().sqrt()),
                   no_expert=int((common[:,t]>.05).sum()),owner_bad=int((hard[:,t]>.05).sum()),
                   cross_incidence=int(a[:,t].sum()),test_incidence=int(b[:,t].sum()),
                   cross_sites=int((a[:,t]>0).sum()),test_sites=int((b[:,t]>0).sum()),
                   either=int((a[:,t]+b[:,t]>0).sum()))


def run(cfg):
    dest = OUT/cfg.tag/'profile.csv'
    if dest.exists():
        raise FileExistsError(dest)
    ref,_,x,scale,_,ds = inputs(cfg)
    _,tracks = next(splits(cfg,ds))
    records = []
    for tag in cfg.models:
        net = copy.deepcopy(ref)
        net.load_state_dict(checkpoint(OUT/tag/'ks.pth')['model'])
        rows = list(profile(net.double(),x.double(),tracks.double(),scale))
        records.extend(dict(tag=tag,**row) for row in rows)
        print(tag,sum(r['cross_incidence'] for r in rows),
              sum(r['test_incidence'] for r in rows)//2,flush=True)
    dest.parent.mkdir(parents=True,exist_ok=True)
    table(dest,records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('models',nargs='+')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    p.set_defaults(name='ks',bursts=True,start='fitF/ks/grow')
    torch.set_num_threads(1)
    run(p.parse_args())
