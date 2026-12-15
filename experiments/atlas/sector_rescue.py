"""Can any existing expert take over? Enumerate only at evaluation time."""
import argparse

import numpy as np
import torch

from crossing_probe import det,solve
from flow_test import heldout
from flow_witness import rhs
from join_collision import Lorenz
from pilot import OUT,prepare
from report import table
from sector_audit import model
from sector_contact import contacts,top
from spatial_fit import margins
from verify import encode


def alternatives(errors,candidates,owner):
    """Both ends must be accurate. Distinct additionally avoids a shared chart."""
    valid = errors<=.05
    same = torch.eye(errors.size(-1),dtype=torch.bool,device=valid.device)
    def distinct(allowed):
        return (allowed[:,0,:,None]&allowed[:,1,None,:]&~same).any((1,2))
    both = valid.any(-1).all(1)
    own = valid[:,:,owner].all(1)
    split = distinct(valid)
    band = distinct(valid&candidates)
    return dict(own=own,both=both,distinct=split,band=band,
                only_same=both&~split,missing=~both,
                missing_both=~valid.any((1,2)))


def states(oracle,ids,s):
    # Query the dense DOP853 solution in the original time intervals.
    paths,frame = np.divmod(ids.ravel(),oracle.length)
    a = np.empty((len(paths),3))
    for i,curve in enumerate(oracle.paths):
        take = paths==i
        if take.any():
            a[take] = curve.sol(curve.t[frame[take]]+.01*s.ravel()[take]).T
    mean,sd = oracle.stats
    x = torch.from_numpy((a-mean)/sd)@oracle.pr.T
    v = torch.from_numpy(.01*rhs(0.,a.T).T/sd)@oracle.pr.T
    return x,v


def dense(net,k,oracle,hits,unit):
    intervals = np.array(list(hits),dtype=int)
    s = np.array([(h['u'],h['v']) for h in hits.values()])
    def chart(x):
        return net.moe.experts[k].encoder(encode(net,x))
    for step in range(7):
        x,v = states(oracle,intervals,s)
        z,dz = torch.func.jvp(chart,(x,),(v,))
        gap = z[1::2]-z[::2]
        a,b = dz[::2],dz[1::2]
        correction,stable = solve(a,b,gap)
        if step<6:
            s = np.clip(s+correction.numpy(),0.,1.)
    angle = det(a,b).abs()/(a.norm(dim=1)*b.norm(dim=1)).clamp_min(1.e-30)
    dist = (x[::2]-x[1::2]).norm(dim=1)*unit
    err = gap.norm(dim=1)
    f = encode(net,x)
    owner = (net.moe.gate(f).argmax(1)==k).view(-1,2).all(1)
    y = net.autoencoder.decode(net.moe.experts[k].decoder(z))
    decoded = (y[::2]-y[1::2]).norm(dim=1)*unit
    inside = torch.from_numpy(((s>1.e-6)&(s<1.-1.e-6)).all(1))
    ok = owner&inside&stable&(angle>1.e-4)&(dist>1.e-5)&(decoded<1.e-8)&(err<1.e-10)
    return x.view(-1,2,x.size(-1))[ok],dist[ok],decoded[ok]


def counts(net,k,points,unit):
    x = points.flatten(0,1)
    h = encode(net,x)
    g = net.moe.gate(h)
    if (g.argmax(1)!=k).any():
        raise ValueError('The winning chart changed')
    f,_ = net.moe.expert_outputs(h)
    y = net.autoencoder.decode(f.flatten(0,1)).unflatten(0,f.shape[:2])
    errors = ((y-x[:,None]).norm(dim=-1)*unit).reshape(len(points),2,-1)
    allowed = (margins(net,h)>0).reshape(errors.shape)
    return alternatives(errors,allowed,k)


@torch.no_grad()
def run(tag,source,seed,arms,clean=False):
    dest = OUT/tag/f'lorenz_{seed}_rescue.csv'
    if dest.exists():
        raise FileExistsError(dest)
    ds,x,*_ = prepare('lorenz',1)
    unit = 1/float((x-x.mean(0)).square().sum(1).mean().sqrt())
    tracks = heldout(ds).double()
    oracle = Lorenz(ds,tracks)
    nets = {a:model(source,seed,a,clean).double().eval() for a in ('difference',*arms)}
    records = []
    for arm,net in nets.items():
        h = torch.cat([encode(net,p) for p in tracks.flatten(0,1).split(512)])
        mask = (margins(net,h)>0).unflatten(0,tracks.shape[:2])
        for k in range(mask.size(-1)):
            path,t = torch.where(mask[:,:-1,k]&mask[:,1:,k])
            _,hits = contacts(net,k,h,tracks,path*tracks.size(1)+t,unit)
            roots = top(hits)
            if not roots:
                continue
            points,dist,decoded = dense(net,k,oracle,roots,unit)
            compare = nets if arm=='difference' else {arm:net}
            for candidate,other in compare.items():
                if len(points):
                    flags = counts(other,k,points,unit)
                else:
                    empty = points.new_empty((0,2,mask.size(-1)))
                    flags = alternatives(empty,empty.bool(),k)
                for size,take in [('all',dist>0.),('forced',dist-decoded>.10)]:
                    if arm==candidate and size=='forced' and flags and (flags['own']&take).any():
                        raise AssertionError('Contradiction with the triangle inequality')
                    stats = {key:int((take&v).sum()) for key,v in flags.items()}
                    records.append(dict(seed=seed,clean=int(clean),expert=k,source=arm,arm=candidate,
                                        group=size,top=len(roots),dense=len(dist),n=int(take.sum()),
                                        max_dist=float(dist.max()) if len(dist) else 0.,**stats))
        print(seed,arm,sum(r['n'] for r in records if r['source']==r['arm']==arm
                           and r['group']=='forced'),flush=True)
    dest.parent.mkdir(parents=True,exist_ok=True)
    table(dest,records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--arms',nargs='+',required=True)
    p.add_argument('--clean',action='store_true')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
