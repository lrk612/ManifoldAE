"""Compare common-plane residuals at chart collisions and length-matched controls."""
import argparse
import math

import torch

from arc_orbit import orbits,refine
from arc_search import collect,distinct,pack,positions
from connected_fit import inputs
from corridor_eval import restore
from corridor_match import control
from pilot import OUT
from rank_core import frames,geometry
from readout_eval import splits
from report import table
from scale_data import training
from spatial_fit import margins
from step_eval import arguments
from verify import encode


def decode_plane(net,expert,q):
    z = expert.encoder(encode(net,q))
    def decoder(t):
        return net.autoencoder.decode(expert.decoder(t))
    eye = torch.eye(z.size(1),device=z.device,dtype=z.dtype)
    jac = torch.stack([torch.func.jvp(decoder,(z,),(v.expand_as(z),))[1] for v in eye],2)
    u,s,_ = torch.linalg.svd(jac,full_matrices=False)
    if (s[:,-1]<=1.e-8*s[:,0]).any():
        raise ArithmeticError('Degenerate decoder.')
    return u


def cases(net,packed,cache,unit,orbit,track):
    obs,ids,data = packed
    membership = torch.cat([margins(net,encode(net,u))>0 for u in obs.split(1024)])
    # Each endpoint is used once as the anchor of a matched comparison.
    triples,planes,matched = [],[],[]
    starts = 0
    for k,(a,t) in enumerate(cache):
        if not len(a):
            continue
        a,t = a.to(ids),t.to(obs)
        x = positions(data,a,t)
        use = (margins(net,encode(net,x))[:,k]>0).view(-1,2).all(1)
        a,t = a[use],t[use]
        starts += len(a)
        if not len(a):
            continue
        expert = net.moe.experts[k]
        if orbit is not None:
            ok,t,p,_ = refine(net,expert,orbit,ids[a],t,unit)
            i = distinct(a[ok],t[ok])
            a,x = a[ok][i],p[ok][i].flatten(0,1)
            if not len(a):
                continue
            use = (margins(net,encode(net,x))[:,k]>0).view(-1,2).all(1)
            a,x = a[use],x.view(-1,2,obs.size(1))[use].flatten(0,1)
        else:
            x = positions(data,a,t)
        if not len(a):
            continue
        y = x.view(-1,2,x.size(1)).flip(1).flatten(0,1)
        mask = membership[:,k]
        j,ok = control(x,y,obs[mask],track[ids[a]].repeat_interleave(2,0),track[mask])
        z = y.clone()
        z[ok] = obs[mask][j[ok]]
        triples.append(torch.stack([x,y,z],1))
        planes.append(decode_plane(net,expert,x))
        matched.append(ok)
    if not triples:
        raise ValueError('No roots to compare.')
    return starts,torch.cat(triples),torch.cat(planes),torch.cat(matched)


def evaluate(ref,triple,plane,match,unit):
    d = plane.size(-1)
    result = []
    data = {}
    for k in (16,64):
        t,g = frames(ref,triple.flatten(0,1),d,k)
        data[k] = (t.view(len(triple),3,-1,d),g.view(-1,3))
    dot = data[16][0].transpose(2,3)@data[64][0]
    drift = (1.-dot.square().sum((2,3))/d).clamp_min(0).sqrt()
    stable = (drift.amax(1)<.25)&(torch.minimum(data[16][1],data[64][1]).amin(1)>.25)
    for k,(basis,g) in data.items():
        pair = []
        for end in (1,2):
            w = triple[:,end]-triple[:,0]
            q = geometry(basis[:,[0,end]],w,plane)
            q.update(gap=g[:,[0,end]].amin(1),drift=drift[:,[0,end]].amax(1),
                     distance=w.norm(dim=1)*unit)
            pair.append(q)
        a,b = pair
        for label,mask in [('all',torch.ones_like(match)),('matched',match),('stable',match&stable)]:
            for name,stat in [('case',a),('control',b)]:
                if name=='control' and label=='all':
                    continue
                row = dict(k=k,group=label,side=name,n=int(mask.sum()))
                if mask.any():
                    for key,t in stat.items():
                        row[key] = float(t[mask].median())
                    row.update(larger=int((a['extra'][mask]>b['extra'][mask]).sum()),
                               near_full=int((stat['extra'][mask]>.9).sum()),
                               flat=int((stat['pair'][mask]<.1).sum()),
                               jointly=int(((stat['pair'][mask]<.1)&(stat['extra'][mask]>.9)).sum()))
                result.append(row)
    return result


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    base,_,x,scale,_,ds = inputs(cfg)
    ref = torch.cat([v.flatten(0,1) for v in training(cfg,x,tracks_only=True)]).to(x.device,torch.double)
    unit = scale/math.sqrt(x.size(1))
    model = restore(cfg,base,'grow_wide').double()
    result = []
    for split,path in splits(cfg,ds):
        if split=='standard':
            continue
        packed = pack([path.double()])
        orbit = orbits(ds,split,*packed[:2]) if cfg.name=='lorenz' else None
        cache,_ = collect(model,x.double(),packed,unit,4,.5)
        track = torch.arange(len(path),device=x.device).repeat_interleave(path.size(1))
        count,triple,plane,match = cases(model,packed,cache,unit,orbit,track)
        rows = evaluate(ref,triple,plane,match,unit)
        result.extend(dict(split=split,starts=count,confirmed=len(triple)//2,**r) for r in rows)
        print(split,count,len(triple)//2,rows[1],flush=True)
    table(dest/'rank.csv',result)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    run(arguments(parser=p))
