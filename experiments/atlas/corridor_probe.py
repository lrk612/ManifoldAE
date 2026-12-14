"""Look upstream of a collision. Simulator information is restricted to held-out checks."""
import argparse
import copy
import math

import torch
from torch.nn.functional import normalize

from arc_orbit import orbits,refine
from arc_search import collect,distinct,pack,positions
from chart_boundary import interpolate
from connected_fit import inputs
from corridor_eval import restore
from coverage_probe import checkpoint
from core.model import BottleneckNet
from flow_witness import rhs
from pilot import OUT,ROOT
from readout_eval import splits
from report import table
from spatial_fit import margins
from step_eval import arguments
from verify import encode


def tangent(decoder,z,w,v):
    """Fractions of the separating chord and two velocities in the decoder image."""
    if z.ndim!=2 or w.ndim!=2 or v.shape!=(len(z),2,w.size(1)) or len(w)!=len(z):
        raise ValueError('Expected two velocities per chord.')
    eye = torch.eye(z.size(1),device=z.device,dtype=z.dtype)
    jac = torch.stack([torch.func.jvp(decoder,(z,),(e.expand_as(z),))[1] for e in eye],2)
    U,s,_ = torch.linalg.svd(jac,full_matrices=False)
    if not torch.isfinite(s).all() or (s[:,-1]<=1.e-8*s[:,0]).any():
        raise ValueError('Cannot assign a regular decoder plane.')
    q = torch.cat([w[:,None],v],1)
    if (q.norm(dim=2)<=1.e-14).any():
        raise ValueError('Undefined direction.')
    projection = (normalize(q,dim=2)@U).norm(dim=2)
    return projection[:,0],projection[:,1:].amin(1)


def difference(x):
    return x[::2]-x[1::2]


def radius(x):
    return (x-x.mean(0)).square().sum(1).mean().sqrt()


def evaluate(net,phase,k,x,v,factors):
    h = encode(net,x)
    t = x.new_full((len(x),1),.99)
    ref = phase.encode(.99*x,t)
    expert = net.moe.experts[k]
    z = expert.encoder(h)
    def decode(q):
        return net.autoencoder.decode(expert.decoder(q))
    w = difference(x)
    distance = w.norm(dim=1)
    def gain(y):
        return difference(y).norm(dim=1)/distance
    chord,velocity = tangent(decode,z[::2],w,v.view(len(w),2,-1))
    top = (net.moe.gate(h).argmax(1).view(-1,2)==k).all(1)
    soft = net(.99*x,t)[0]
    return dict(hidden0=gain(ref)*factors[0],hidden=gain(h)*factors[1],
                p1=gain(phase.decode(ref)),global_gain=gain(net.autoencoder.decode(h)),
                chord=chord,velocity=velocity,soft_gain=gain(soft),both_top=top,
                coord=difference(z).norm(dim=1),decoded=gain(decode(z)))


def pair_summary(net,phase,packed,cache,orbit,x,unit,track=None,witness=None):
    frames,ids,edges = packed
    if track is not None:
        from corridor_match import contrast,summarize
        controls = []
        support = torch.cat([margins(net,encode(net,p))>0 for p in frames.split(512)])
    factors = (radius(x)/radius(phase.encode(.99*x,x.new_full((len(x),1),.99))),
               radius(x)/radius(encode(net,x)))
    items = []
    starts = 0
    for k,(a,t) in enumerate(cache):
        if not len(a):
            continue
        a,t = a.to(x.device),t.to(x)
        obs = positions(edges,a,t)
        live = (margins(net,encode(net,obs))[:,k]>0).view(-1,2).all(1)
        a,t = a[live],t[live]
        if not len(a):
            continue
        starts += len(a)
        which = ids[a]
        if orbit is not None:
            # Keep only deduplicated roots that remain in the actual chart after re-solving.
            ok,t,p,_ = refine(net,net.moe.experts[k],orbit,ids[a],t,unit)
            keep = distinct(a[ok],t[ok])
            q = p[ok][keep].flatten(0,1)
            if not len(q):
                continue
            valid = (margins(net,encode(net,q))[:,k]>0).view(-1,2).all(1)
            q = q.view(-1,2,x.size(1))[valid].flatten(0,1)
            which = which[ok][keep][valid]
            if not len(q):
                continue
            _,c,s,proj = orbit
            state = (q@torch.linalg.pinv(proj)).cpu().numpy()*s+c
            v = torch.from_numpy(rhs(0.,state.T).T/s).to(proj)@proj
        else:
            part = tuple(e[a.flatten()] for e in edges)
            q,v = interpolate(part,t.reshape(-1,1),'hermite')
        if witness is not None:
            witness.append((k,q))
        items.append(evaluate(net,phase,k,q,v,factors))
        if track is not None:
            controls.append(contrast(net,k,q,which,frames,track,support))
    if not items:
        return dict(starts=starts,confirmed=0)
    result = {key:torch.cat([item[key] for item in items]) for key in items[0]}
    if not all(torch.isfinite(q).all() for q in result.values()):
        raise ArithmeticError('Nonfinite root diagnostic.')
    top = result['both_top']
    plane = (result['chord']<.25)&(result['velocity']>.95)
    rec = dict(starts=starts,confirmed=len(top),owned=int(top.sum()),normal=int(plane.sum()),
               p1_visible=int((result['p1']>.5).sum()),
               retained=int((result['hidden']>.1).sum()),
               code_max=float(result['coord'].max()),decoder_max=float(result['decoded'].max()))
    for key in ('hidden0','hidden','p1','global_gain','chord','velocity','soft_gain'):
        rec[key] = float(result[key].median())
    if track is not None:
        rec.update(summarize(controls))
    return rec


@torch.no_grad()
def run(cfg):
    folder = OUT/cfg.tag
    folder.mkdir(parents=True,exist_ok=False)
    base,_,x,scale,_,ds = inputs(cfg)
    unit = scale/math.sqrt(x.size(1))
    phase = BottleneckNet(x.size(1))
    source = cfg.source if cfg.name=='ks' else ROOT
    phase.load_state_dict(checkpoint(source/'log'/cfg.name/'x64_z64/seed1/model.pth'))
    phase.to(x.device).double().eval()
    result = []
    models = {}
    for tag in cfg.modes:
        opt = copy.copy(cfg)
        opt.models = cfg.grow if tag.startswith('grow_') else cfg.across
        models[tag] = restore(opt,base,tag).double()
    for split,run in splits(cfg,ds):
        if cfg.name=='ks' and split!='bursts':
            continue
        buf = pack([run.double()])
        orbit = orbits(ds,split,*buf[:2]) if cfg.name=='lorenz' else None
        for tag,net in models.items():
            cache,_ = collect(net,x.double(),buf,unit,4,.5)
            track = torch.arange(len(run),device=x.device).repeat_interleave(run.size(1)) if cfg.match else None
            row = pair_summary(net,phase,buf,cache,orbit,x.double(),unit,track)
            print(split,tag,row,flush=True)
            result.append(dict(tag=tag,split=split,**row))
    table(folder/('matched.csv' if cfg.match else 'probe.csv'),result)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--match',action='store_true')
    p.add_argument('--grow',required=True)
    p.add_argument('--across',required=True)
    p.add_argument('--modes',nargs='+',default=['grow_none','across_frame','across_align'])
    run(arguments(parser=p))
