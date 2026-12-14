"""Test local inverse derivatives in a common held-out plane of observations."""
import argparse
import math
import torch

from edge_eval import config,setup
from edge_fit import load
from jet_fit import PLANE
from jet_plane import transverse
from readout_eval import splits
from report import table
from spatial_fit import margins
from verify import encode


def samples(track):
    # Native odd frames. Neither the estimated trajectory midpoint nor its derivative
    # is reused from the quintic training loss. Mask endpoints lacking two neighbors.
    n,m,d = track.shape
    middle = torch.arange(1,m-1,2,device=track.device)
    i = (torch.arange(n,device=track.device)[:,None]*m+middle).flatten()
    obs = track.reshape(-1,d)
    return i,obs[i],.5*(obs[i+1]-obs[i-1])


def plane(x,dx,ids):
    # Consecutive centers two steps apart share a boundary frame.
    # For an odd run length, insert a gap between the last and first centers.
    index = torch.arange(len(ids),device=x.device)
    if len(ids):
        index[1:] += (ids.diff()!=2).long().cumsum(0)
    dy,share = transverse(x,dx,index)
    return torch.nn.functional.normalize(torch.stack([dx,dy],1),dim=2),share


def errors(net,k,x,Q):
    def branch(p):
        local = net.moe.experts[k]
        z = local.encoder(encode(net,p))
        return net.autoencoder.decode(local.decoder(z))
    a,b = Q.unbind(1)
    def push(v):
        return torch.func.jvp(branch,(x,),(v,))[1]
    residual = torch.stack([push(a)-a,push(b)-b],1)
    # Largest singular value of the residual on the estimated two-plane.
    normal = residual@residual.transpose(1,2)
    aa,ab,bb = normal[:,0,0],normal[:,0,1],normal[:,1,1]
    norm = ((aa+bb+torch.hypot(aa-bb,2*ab))*.5).sqrt()
    return torch.stack([aa.sqrt(),bb.sqrt(),norm],1)


def stats(values,base):
    if not len(values) or not torch.isfinite(values).all():
        raise ValueError('No valid derivative diagnostics.')
    good,old = values[:,2]<1.,base[:,2]<1.
    along,across,peak = values.T
    rms = lambda f:float(f.norm()/math.sqrt(len(f)))
    return dict(n=len(values),along=rms(along),across=rms(across),worst=rms(peak),
                maximum=float(peak.max()),certified=int(good.sum()),lost=int((old&~good).sum()),
                rescued=int((~old&good).sum()))


@torch.no_grad()
def run(cfg):
    if cfg.train or cfg.sample:
        raise ValueError('Expected held-out trajectories.')
    folder,bank,x,_,_,ds = setup(cfg)
    for tag,net in load(bank['base'],x,cfg.plane,PLANE).items():
        if tag!='base':
            bank[tag] = net
    records = []
    for split,v in splits(cfg,ds):
        ids,obs,dx = samples(v.double())
        use = margins(bank['base'],encode(bank['base'],obs))>0
        estimates = {t:[] for t in bank}
        shares = []
        for k,take in enumerate(use.T):
            pts = obs[take]
            Q,share = plane(pts,dx[take],ids[take])
            valid = share>0
            if not valid.any():
                continue
            shares.append(share[valid])
            for tag,net in bank.items():
                for p,B in zip(pts[valid].split(512),Q[valid].split(512)):
                    estimates[tag].append(errors(net,k,p,B))
        ref = torch.cat(estimates['base'])
        for tag,parts in estimates.items():
            r = stats(torch.cat(parts),ref)
            records.append(dict(split=split,tag=tag,points=len(obs),support=int(use.sum()),
                                share=float(torch.cat(shares).mean()),**r))
            print(split,tag,r['certified'],r['n'],round(r['worst'],6),flush=True)
    table(folder/'plane.csv',records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plane',required=True)
    run(config(p))
