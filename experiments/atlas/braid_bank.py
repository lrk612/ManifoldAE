"""Build windows using training edges only. Root solving is a separate, later audit."""
import argparse
import math

import torch

from arc_search import knots,pack
from braid_geom import align,at,axis,flip,matched,offsets
from connected_fit import inputs
from corridor_audit import track_ids
from corridor_eval import restore
from latent_probe import normalize
from pilot import OUT
from report import table
from scale_data import training
from separator_rank import contains,keys,mine
from step_eval import arguments
from verify import encode


def nearest(mid,ids,k,block=256):
    """Neither adjacent edges nor the edge itself may be a neighbor."""
    if len(mid)<=k+3 or k<1 or ids.shape!=(len(mid),):
        raise ValueError('Invalid nearest-edge search.')
    codes = []
    for a in range(0,len(mid),block):
        part = slice(a,a+block)
        d = torch.cdist(mid[part],mid,compute_mode='donot_use_mm_for_euclid_dist')
        d[(ids[part,None]-ids[None]).abs()<=1] = torch.inf
        j = d.topk(k,largest=False).indices
        i = torch.arange(a,a+len(j),device=j.device)[:,None]
        codes.append((i.minimum(j)*len(mid)+i.maximum(j)).flatten())
    ids = torch.cat(codes).unique()
    return torch.stack([ids//len(mid),ids%len(mid)],1)


def windows(x,z,unit):
    good,t,c = align(x)
    mono,v,_ = align(z)
    u = axis(z)[0]
    p = at(x,t)
    dist = (p[:,1]-p[:,0]).norm(dim=-1)*unit
    valid = good&mono&(dist.amin(1)>1.e-5)
    raw = torch.linspace(0.,1.,t.size(2),device=t.device,dtype=t.dtype).expand_as(t)
    signs = torch.stack([flip(offsets(at(z,q),u)) for q in (raw,t,v)],1)
    return valid,c,dist.amin(1),t,v,u,signs


def coordinates(net,x,h,k):
    fit = encode(net,x)
    scores = net.moe.gate(fit)
    mask = scores.amax(1)-scores[:,k]<.5
    model = net.moe.experts[k].encoder
    center,W = normalize(x[mask],model(fit[mask]))
    z = torch.cat([model(t) for t in h.flatten(0,1).split(2048)])
    return ((z-center)@W).view(*h.shape[:2],2),W


@torch.no_grad()
def build(net,x,buf,track,unit,width,dense=False):
    _,ids,data = buf
    samples = knots(data,8)
    pair = nearest(samples[:,4],ids,width)
    h = torch.cat([encode(net,v) for v in samples.flatten(0,1).split(2048)])
    s = net.moe.gate(h)
    live = (s.amax(1,keepdim=True)-s<.5).view(len(ids),9,-1).all(1)
    rows,whole,transforms = [],[],[]
    for k in range(live.size(1)):
        z,W = coordinates(net,x,h.view(len(ids),9,-1),k)
        transforms.append(W)
        take = pair[live[pair,k].all(1)]
        if not len(take):
            continue
        whole.append(torch.cat([take,take.new_full((len(take),1),k)],1))
        for q in take.split(3072):
            keep,c,d,t,v,u,signs = windows(samples[q],z[q],unit)
            rows.append(tuple(r[keep] for r in (q,q.new_full((len(q),),k),c,d,t,v,u,signs)))
    a,k,c,d,t,v,u,sign = map(torch.cat,zip(*rows))
    cross = track[a[:,0]]!=track[a[:,1]]
    # Stratify by chart, track relationship, half-octaves of distance and direction cosine.
    group = torch.stack([k,cross.long(),(2*torch.log2(d)).floor().long(),(c*10).floor().long()],1)
    chosen = {}
    for i,mode in enumerate(('clock','observed','latent')):
        chosen[mode] = torch.where(sign[:,i])[0]
        chosen[mode+'_random'] = matched(sign[:,i],group,193+i)
    bank = dict(transform=torch.stack(transforms).cpu())
    if dense:
        return dict(pair=a,k=k,t=v,axis=u,marked=sign[:,2],transform=bank['transform'])
    for mode,index in chosen.items():
        times = v if mode.startswith('latent') else t
        if mode.startswith('clock'):
            times = torch.linspace(0.,1.,5,device=t.device,dtype=t.dtype).expand_as(t)
        bank[mode] = dict(pair=a[index].cpu(),k=k[index].cpu(),t=times[index].cpu(),axis=u[index].cpu())
    print('screen',len(pair),len(a),{m:len(j) for m,j in chosen.items()},flush=True)
    return bank,pair,torch.cat(whole),a,k,cross,chosen


def audit(net,x,buf,track,unit,selection):
    _,near,whole,a,k,cross,chosen = selection
    ref = mine(net,x,buf,unit)
    n = len(buf[0])
    ids = buf[1]
    roots = ref['inside']
    edges = torch.stack([(roots//n)%n,roots%n],1)
    mapping = ids.new_full((n,),-1)
    mapping[ids] = torch.arange(len(ids),device=ids.device)
    e = mapping[edges]
    near_root = contains(near[:,0]*len(ids)+near[:,1],e[:,0]*len(ids)+e[:,1])
    unique = keys(k,ids[a],n)
    if len(unique.unique())!=len(k):
        raise ArithmeticError('Duplicate windows.')
    hit = contains(roots,unique)
    fields = dict(roots=ref['count'],unique=len(roots),cross_roots=int((track[e[:,0]]!=track[e[:,1]]).sum()),
                  near=len(near),near_hit=int(near_root.sum()),supported=len(whole),
                  supported_hit=int(contains(roots,keys(whole[:,2],ids[whole[:,:2]],n)).sum()))
    rows = []
    pools = dict(all=torch.arange(len(k),device=k.device),**chosen)
    for tag,idx in pools.items():
        rows.append(dict(tag=tag,n=len(idx),hit=int(hit[idx].sum()),across=int(cross[idx].sum()),
                         cross_hit=int((hit[idx]&cross[idx]).sum()),**fields))
        print(tag,len(idx),rows[-1]['hit'],flush=True)
    return rows


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    base,_,x,scale,_,_ = inputs(cfg)
    net = restore(cfg,base,'band').double()
    unit = scale/math.sqrt(x.size(1))
    runs = [v.to(x.device,torch.double) for v in training(cfg,x,tracks_only=True)]
    buf = pack(runs)
    track = track_ids(runs)[buf[1]]
    selection = build(net,x.double(),buf,track,unit,cfg.width)
    torch.save(dict(name=cfg.name,start=cfg.start,models=cfg.models,width=cfg.width,
                    bank=selection[0]),dest/'windows.pth')
    table(dest/'audit.csv',audit(net,x.double(),buf,track,unit,selection))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--width',type=int,default=32)
    run(arguments(parser=p))
