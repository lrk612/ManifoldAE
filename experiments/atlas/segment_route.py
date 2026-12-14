"""Reassign an entire short training arc at a transverse intersection."""
import argparse
import copy
import math

import torch

from arc_access import alternatives
from arc_gate import risk
from arc_search import options,tracks
from connected_fit import inputs
from jet_detect import positions
from jet_paths import evaluate,stencil
from pilot import OUT
from receiver_fit import signature
from receiver_offer import Offer,optimize
from receiver_sites import archive
from report import table
from scale_fit import build
from segment_mine import load


def adjacent(ids,pair):
    """Use a neighboring edge only if it shares an endpoint in the same run."""
    if (ids.ndim!=1 or ids.dtype!=torch.long or (ids.diff()<1).any() or
            pair.dtype!=torch.long or ((pair<0)|(pair>=len(ids))).any()):
        raise ValueError('Invalid edge indices.')
    indices = []
    for step in (-1,1):
        j = (pair+step).clamp(0,len(ids)-1)
        indices.append(torch.where(ids[j]==ids[pair]+step,j,pair))
    return indices


def arcs(coeff,ids,pair,t,span):
    """The midpoint of the central edge is always column 3 for arc_gate.basis."""
    if span not in (1,3):
        raise ValueError('Use one or three edges.')
    grid = torch.linspace(0.,1.,5,device=coeff.device,dtype=coeff.dtype)
    pieces = [positions(coeff,pair,t)[:,None]]
    for edge in [pair]+(adjacent(ids,pair) if span==3 else []):
        pieces.append(evaluate(coeff[edge.flatten()],grid[None,:,None])[0])
    return torch.cat(pieces,1)


def group(base,packed,cache,unit,span):
    pts,ids,_ = packed
    coeff = stencil(pts,ids,5)
    entries = [(i,p.to(ids),t.to(pts)) for i,(p,t) in enumerate(cache) if len(p)]
    if not entries:
        return None
    k = torch.cat([p.new_full((len(p),),i) for i,p,t in entries])
    pair,t = [torch.cat(a) for a in list(zip(*entries))[1:]]
    points = arcs(coeff,ids,pair,t,span)
    s,e = alternatives(base,points,unit)
    if not (torch.isfinite(s).all() and torch.isfinite(e).all()):
        raise ValueError('Invalid expert output.')
    record = [a.unflatten(0,(-1,2)) for a in (points,s,e)]
    code = record[1][:,:,0]
    src = code.gather(2,k[:,None,None].expand(-1,2,1)).squeeze(2)
    if not (code.amax(2)-src<.5).all():
        raise ValueError('Initial intersection is not inside the indicated chart.')
    return k,*record,ids[pair],t


def radial(x,c,w):
    """Form distances directly. Expanded squared norms lose narrow KS switches."""
    if torch.autograd.forward_ad.unpack_dual(x).tangent is None:
        dist = torch.cdist(x,c,compute_mode='donot_use_mm_for_euclid_dist')
        return torch.exp(-.5*(dist/w).square())
    # cdist has no forward-mode AD rule. Use the same squared distances in blocks.
    return torch.cat([torch.exp(-.5*(u[:,None]-c).square().sum(2)/w.square())
                      for u in x.split(128)])


class DirectOffer(Offer):
    def forward(self,h):
        raw = self.original(h)
        if not len(self.centers):
            return raw
        d,t = self.centers.size(1),h[:,-1:]
        phi = radial(h[:,-d-1:-1],self.centers,self.width)
        v = self.width.square().median()/d
        strength = ((v+(.01/.99)**2)/(v+((1.-t)/t).square())).clamp_max(1.)
        return raw+4.*strength*torch.tanh(phi@self.coef)


def attach(base,state):
    net = copy.deepcopy(base)
    ref = next(net.parameters())
    centers,width,coef = (a.to(ref) for a in state)
    if not (torch.isfinite(centers).all() and torch.isfinite(coef).all() and
            torch.isfinite(width).all() and (width>0).all()):
        raise ValueError('Invalid gate parameters.')
    net.moe.gate = DirectOffer(net.moe.gate,centers,width,coef)
    return net.eval()


def restore(base,x,folder):
    data = torch.load(OUT/folder/'arcs.pth',map_location='cpu',weights_only=True)
    if data['source']!=signature(base,x):
        raise ValueError('Different chart weights or observations.')
    return dict(base=base,**{k:attach(base,v) for k,v in data['gates'].items()})


def train(cfg):
    if not cfg.train or cfg.sample:
        raise ValueError('Use training observations only.')
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    raw,_,x,scale,_,ds = inputs(cfg)
    base = build(raw,x,cfg.fit)['base'].double().eval().requires_grad_(False)
    unit = scale/math.sqrt(x.size(1))
    (_,v), = tracks(cfg,x,ds)
    packed,wide = archive(base,v,cfg.search,'train')
    cache = load(cfg.mined,base,packed,'train')
    pts,ids,_ = packed
    s,e = alternatives(base,pts[:,None],unit)
    # Wide Hermite screen includes currently inactive crossings for the leak penalty.
    buffer = risk(base,packed,wide) if any(len(p) for p,_ in cache) else None
    gates,rows = {},[]
    for span,tag in ((1,'one'),(3,'span')):
        batch = group(base,packed,cache,unit,span)
        if batch is None:
            params = (pts[:0],pts[:0,0],s[:0,0])
            rec = dict(targets=0,kernels=0,recovered=0)
        else:
            params,rec = optimize(batch,batch,pts,ids,s[:,0],e[:,0],buffer,cfg.steps)
        gates[tag] = tuple(a.cpu() for a in params)
        # Unchanged decoder weights mean there is no recovery by decoder training.
        row = dict(tag=tag,span=span,roots=0 if batch is None else len(batch[0]),
                   targets=rec['targets'],kernels=rec['kernels'])
        print(row,flush=True)
        rows.append(row)
    torch.save(dict(source=signature(base,x),gates=gates),folder/'arcs.pth')
    table(folder/'route.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mined',required=True)
    p.add_argument('--search',required=True)
    p.add_argument('--steps',type=int,default=200)
    train(options(p))
