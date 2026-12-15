"""Do moving intersections stay in the same small rectangle of trajectory times?"""
import argparse
import copy
import math

import torch

from arc_search import knots,pack
from braid_eval import check
from connected_fit import inputs
from corridor_eval import restore
from coverage_probe import checkpoint
from pilot import OUT
from report import table
from scale_data import training
from spatial_fit import margins
from step_eval import arguments
from verify import encode


def boundary(a,b):
    """Counterclockwise image of the boundary under (s,t) -> a(s)-b(t)."""
    return torch.cat([a[:,:-1]-b[:,:1],a[:,-1:]-b[:,:-1],
                      a[:,1:].flip(1)-b[:,-1:],a[:,:1]-b[:,1:].flip(1)],1)


def winding(curve):
    q = curve.roll(-1,1)
    angle = torch.atan2(curve[:,:,0]*q[:,:,1]-curve[:,:,1]*q[:,:,0],(curve*q).sum(2))
    turns = angle.sum(1)/(2*math.pi)
    v = q-curve
    alpha = (-(curve*v).sum(2)/v.square().sum(2).clamp_min(1.e-30)).clamp(0,1)
    radius = (curve+alpha[:,:,None]*v).norm(dim=2).amin(1)
    reliable = (radius>1.e-10)&((turns-turns.round()).abs()<1.e-7)
    return turns.round().long(),reliable


def degree(a,b):
    vals,ok = zip(*(winding(boundary(a[:,::j],b[:,::j])) for j in (4,2,1)))
    stable = torch.stack(ok).all(0)&(torch.stack(vals)==vals[-1]).all(0)
    return vals[-1],stable


def build(ids,pair,pad):
    """Clip neither curve. Exclude runs crossing a track endpoint or a common frame."""
    p = pair.sort(1).values
    ix = p[:,:,None]+torch.arange(-pad,pad+1,device=p.device)
    ok = (ix>=0).all((1,2))&(ix<len(ids)).all((1,2))
    ok &= (ids[p[:,1]]-ids[p[:,0]]>2*pad+1)
    valid = (ids[ix[ok]].diff(dim=2)==1).all((1,2))
    return torch.where(ok)[0][valid],ix[ok][valid]


def curves(models,r,data,ids,pad):
    take,ix = build(ids,r['pair'],pad)
    chart = r['k'][take]
    live = torch.zeros(len(take),device=ids.device,dtype=torch.bool)
    # Compute each chart on each distinct original edge once.
    codes = {t:data[0].new_zeros(len(ix),2,16*(2*pad+1)+1,2) for t in models}
    for k in chart.unique().tolist():
        choose = chart==k
        edges,which = ix[choose].unique(return_inverse=True)
        y = knots(tuple(v[edges] for v in data),16)
        band = models['band']
        h = torch.cat([encode(band,x) for x in y.flatten(0,1).split(1024)])
        use = torch.cat([margins(band,b)[:,k]>0 for b in h.split(1024)])
        live[choose] = use.view(-1,17).all(1)[which].all((1,2))
        for tag,net in models.items():
            encoder = net.moe.experts[k].encoder
            z = torch.cat([encoder(b) for b in h.split(1024)]).view(-1,17,2)[which]
            codes[tag][choose] = torch.cat([z[:,:,:,:-1].flatten(2,3),z[:,:,-1,-1:]],2)
    return r['gap'][take],live,codes


def compare(r,ids,data,models,pad):
    gap,live,codes = curves(models,r,data,ids,pad)
    old,ok = degree(*codes['band'].unbind(1))
    rows = []
    for tag,z in codes.items():
        new,sure = degree(*z.unbind(1))
        for cutoff in (0.,.05,.1):
            use = (gap>cutoff)&live
            keep = use&ok&(old!=0)
            valid = keep&sure
            rows.append(dict(tag=tag,pad=pad,cutoff=cutoff,n=int((r['gap']>cutoff).sum()),
                             full=int((gap>cutoff).sum()),inside=int(use.sum()),stable=int((use&ok).sum()),
                             degree=int(keep.sum()),paired=int(valid.sum()),same=int((valid&(old==new)).sum()),
                             nonzero=int((valid&(new!=0)).sum()),vanished=int((valid&(new==0)).sum())))
    return rows


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    base,_,x,_,_,_ = inputs(cfg)
    raw = checkpoint(OUT/cfg.roots/'roots.pth')
    if (raw['name'],raw['start'],raw['models'])!=(cfg.name,cfg.start,cfg.reference):
        raise ValueError('Different root bank.')
    r = {k:v.to(x.device) for k,v in raw['roots'].items()}
    _,ids,data = pack([v.to(x.device,torch.double) for v in training(cfg,x,tracks_only=True)])
    models = {}
    for tag in ('band','double','point','relative','absolute','half'):
        ref = copy.copy(cfg)
        ref.models = dict(band=cfg.reference,double=cfg.combined).get(tag,cfg.models)
        model = restore(ref,base,tag).double()
        if tag!='band':
            check(models['band'],model)
        models[tag] = model
    rows = []
    for pad in (0,1,3):
        result = compare(r,ids,data,models,pad)
        rows.extend(result)
        print(pad,result[-3],result[-1],flush=True)
    table(dest/'degree.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('models','combined','reference','roots'):
        p.add_argument('--'+key,required=True)
    run(arguments(parser=p))
