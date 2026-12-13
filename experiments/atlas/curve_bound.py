"""Numerical distance bounds to fixed scalar decoder arcs in observation space.

Any Hard router and any codes in these intervals are allowed. No assertion about
other weights, extrapolation, Soft mixtures or directed floating-point rounding.
"""
import argparse
from math import log1p, exp, sqrt
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from pilot import OUT, ROOT
from coverage_probe import checkpoint, fields, pde
from pde_transfer import encode
from report import table


def activation(layer,c,s,r):
    """Enclose f(c+s*t+e) by C+S*t+E for |t|<=1, |e|<=r elementwise."""
    h = s.abs()+r
    if isinstance(layer,nn.ReLU):
        # A crossing interval has the largest secant gap at zero.
        a = ((c+h).relu()-(c-h).relu())/(2*h).clamp_min(torch.finfo(c.dtype).tiny)
        a = torch.where(c>=h,1.,torch.where(c<=-h,0.,a))
        gap = (h-c).relu()*a
        center = (c+h).relu()-a*h-gap/2
        return center,a*s,a*r+gap/2
    if not isinstance(layer,nn.Softplus) or layer.beta<=0:
        raise TypeError(layer)
    # The ideal Softplus lies above its tangent with a remainder at most
    # max(f'')*h^2/2. Curvature is largest at the point closest to zero.
    beta = layer.beta
    q = torch.sigmoid(-beta*(c.abs()-h).relu())
    gap = .5*beta*q*(1-q)*h.square()
    a = torch.sigmoid(beta*c)
    center = torch.logaddexp(beta*c,torch.zeros_like(c))/beta
    # PyTorch switches to identity at beta*x > threshold. Include its jump
    # on crossing intervals and use the exact linear map above the threshold.
    threshold = layer.threshold
    cut = (beta*(c+h)>threshold).to(c.dtype)*(log1p(exp(-threshold))/beta)
    linear = beta*(c-h)>threshold
    return (torch.where(linear,c,center+(gap-cut)/2),
            torch.where(linear,s,a*s),torch.where(linear,r,a*r+(gap+cut)/2))


def propagate(layers,state):
    """Keep the shared scalar slope signed. Only remainder boxes lose signs."""
    c,s,r = state
    for layer in layers:
        if isinstance(layer,nn.Linear):
            c,s,r = layer(c),F.linear(s,layer.weight),F.linear(r,layer.weight.abs())
        elif isinstance(layer,nn.ConvTranspose2d):
            kwargs = dict(stride=layer.stride,padding=layer.padding,
                          output_padding=layer.output_padding,groups=layer.groups,
                          dilation=layer.dilation)
            c = layer(c)
            s = F.conv_transpose2d(s,layer.weight,**kwargs)
            r = F.conv_transpose2d(r,layer.weight.abs(),**kwargs)
        else:
            c,s,r = activation(layer,c,s,r)
    return c,s,r


def enclosure(base,expert,mid,half):
    # Compose the two consecutive affine layers before taking absolute values.
    first,act,last = expert.decoder
    shared = base.from_bottleneck
    c,s,r = propagate((first,act),(mid,half,torch.zeros_like(mid)))
    w = shared.weight@last.weight
    state = shared(last(c)),F.linear(s,w),F.linear(r,w.abs())
    grid = [v.reshape(-1,*base.deep_shape) for v in state]
    return tuple(v.flatten(1) for v in propagate(base.decoder,grid))


def distances(x,x2,c,s,r,y):
    """Nearest affine segment minus box radius, and nearest true decoded midpoint."""
    xc,xs,xy = (x@torch.cat((c,s,y)).T).chunk(3,dim=1)
    dot = xs-(c*s).sum(1)
    ss = s.square().sum(1)
    t = (dot/ss.clamp_min(torch.finfo(x.dtype).tiny)).clamp(-1,1)
    d2 = x2+c.square().sum(1)-2*xc+t*(t*ss-2*dot)
    lower = (d2.clamp_min(0).sqrt()-r.norm(dim=1)).amin(1).clamp_min(0)
    upper = (x2+y.square().sum(1)-2*xy).amin(1).clamp_min(0).sqrt()
    return lower,upper


@torch.no_grad()
def ranges(net,train,margin=.5):
    p = next(net.parameters())
    h = torch.cat([encode(net.autoencoder,x.to(p)) for x in train.split(32)])
    scores = net.moe.gate(h)
    use = scores.amax(1,keepdim=True)-scores<margin
    result = []
    for k,expert in enumerate(net.moe.experts):
        z = expert.encoder(h[use[:,k]])
        if not len(z) or z.shape[1]!=1 or not torch.isfinite(z).all():
            raise ValueError(f'Need finite scalar coordinates for expert {k} on training support.')
        result.append((float(z.min()),float(z.max()),len(z)))
    return result


@torch.no_grad()
def bounds(net,x,limits,scale,segments,expand,batch=32):
    """Return per-point lower and upper bounds in the same units as coverage_probe."""
    x2 = torch.cat([v.square().sum(1,keepdim=True) for v in x.split(128)])
    lo = x.new_full((len(x),),float('inf'))
    hi = lo.clone()
    radius = x.new_zeros(())
    base = net.autoencoder
    if len(limits)!=len(net.moe.experts):
        raise ValueError('Need one interval per expert.')
    for expert,(a,b,_) in zip(net.moe.experts,limits):
        pad = expand*(b-a)
        ends = torch.linspace(a-pad,b+pad,segments+1,device=x.device,dtype=x.dtype)
        for interval in torch.stack((ends[:-1],ends[1:]),1).split(batch):
            mid = interval.mean(1,keepdim=True)
            half = (interval[:,1:]-interval[:,:1])/2
            c,s,r = enclosure(base,expert,mid,half)
            y = base.decode(expert.decoder(mid))
            lower,upper = distances(x,x2,c,s,r,y)
            lo,hi = torch.minimum(lo,lower),torch.minimum(hi,upper)
            radius = torch.maximum(radius,r.norm(dim=1).max())
    unit = scale/sqrt(x.shape[1])
    if not torch.isfinite(lo+hi+radius).all() or ((lo-hi)*unit>1.e-7).any():
        raise ArithmeticError('Invalid numerical enclosure.')
    return lo*unit,hi*unit,float(radius*unit)


@torch.no_grad()
def run(cfg):
    name = cfg.name
    dest = OUT/cfg.tag/f'{name}.csv'
    if dest.exists():
        raise FileExistsError(dest)
    # Keep the large training pool on CPU until a split is requested.
    tracks,scale,models = fields(name,cfg,cfg.models)
    raw = pde.load_data(name)['diffusion_train']
    stats = checkpoint(cfg.source/'log'/name/f'x{raw.shape[1]}_z64/seed1/normalization.pth')
    train = (raw-stats['center'])/stats['scale']
    del raw
    rows = []
    for tag,net in models.items():
        net = net.eval().requires_grad_(False).to(device=cfg.device,dtype=torch.float64)
        limits = ranges(net,train)
        for split in cfg.splits:
            x = (train if split=='train' else tracks.flatten(0,1)).to(next(net.parameters()))
            for expand in (0.,.5):
                l,u,rad = bounds(net,x,limits,scale,cfg.segments,expand,cfg.batch)
                row = dict(name=name,model=tag,split=split,n=len(x),segments=cfg.segments,
                           expand=expand,scale=scale,max_radius=rad)
                for k,(a,b,n) in enumerate(limits):
                    pad = expand*(b-a)
                    row.update({f'n{k}':n,f'z{k}_min':a-pad,f'z{k}_max':b+pad})
                for side,v in [('lower',l),('upper',u)]:
                    row[side+'_rms'] = float(v.square().mean().sqrt())
                    row[side+'_max'] = float(v.max())
                    row[side+'_bad'] = int((v>.05).sum())
                rows.append(row)
                print(row,flush=True)
            del x
    dest.parent.mkdir(exist_ok=True,parents=True)
    table(dest,rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('lo','cylinder'))
    p.add_argument('tag')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    p.add_argument('--models',nargs='+',default=['matched'])
    p.add_argument('--splits',nargs='+',choices=['train','test'],default=['test'])
    p.add_argument('--segments',type=int,default=1024)
    p.add_argument('--batch',type=int,default=32)
    args = p.parse_args()
    if args.segments<1 or not 1<=args.batch<=64:
        p.error('Use positive segments and batch size in [1,64].')
    torch.set_num_threads(1)
    run(args)
