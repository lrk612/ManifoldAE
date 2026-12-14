"""Separate preserving every observed overlap from retaining inactive collision witnesses."""
import argparse
import math

import torch

from arc_gate import margin,risk
from arc_search import options,tracks
from connected_fit import inputs
from pilot import OUT
from receiver_fit import signature
from receiver_sites import archive
from report import table
from reserve_route import raw_scores
from ribbon_fit import apply,attach,prepare,train,kernel,gain
from ribbon_limit import project,residual,shared,inequalities
from ribbon_local import local
from ribbon_path import diagnostics
from scale_fit import build
from segment_calibrate import attach as calibrate
from segment_calibrate import fit as adjust,sites
from segment_select import load as selected
from verify import encode


def restrict(walls,amount):
    if not 0<=amount<=len(walls[0]):
        raise ValueError('Invalid number of witnesses.')
    return tuple(a[:amount] for a in walls)


def tie_walls(wall,n,base,net,basis,runs,unit):
    """Constrain just the originally successful tie positions and their two decoded outputs."""
    initial = restrict(wall,n)
    event = sites(net,runs,unit)
    if event is None or not event[-1].any():
        return initial
    obs,ij,y,tie = event
    v = torch.cat((obs[tie,None],y[tie]),1).flatten(0,1)
    pair = ij[tie].repeat_interleave(3,0)
    A = torch.cat([kernel(a,*basis) for a in v.split(1024)])
    s = raw_scores(net,v)
    extra = inequalities(A,gain(s,raw_scores(base,v)),shared(s,pair))
    return tuple(torch.cat((u,a)) for u,a in zip(initial,extra))


def restore(base,x,routes,calib,folder):
    net = selected(base,x,routes,calib)['normal']
    data = torch.load(OUT/folder/'release.pth',map_location='cpu',weights_only=True)
    if data['source']!=signature(net,x):
        raise ValueError('Changed model or observations.')
    bank = dict(normal=net)
    for tag,W in data['weights'].items():
        bank[tag] = attach(base,net,(*data['basis'],W))
    bank['refit'] = calibrate(base,bank['release'],data['calib'])
    return bank


@torch.no_grad()
def run(cfg):
    if not cfg.train or cfg.sample:
        raise ValueError('Training trajectories required.')
    raw,_,x,scale,_,ds = inputs(cfg)
    base = build(raw,x,cfg.fit)['base'].double().eval().requires_grad_(False)
    net = selected(base,x,cfg.routes,cfg.calib)['normal']
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    (_,paths), = tracks(cfg,x,ds)
    runs = [v.double() for v in paths]
    unit = scale/math.sqrt(x.size(1))
    packed,cache = archive(base,paths,cfg.search,'train')
    wide = risk(base,packed,cache)
    basis,objective,edges,wall,roots,info = prepare(base,net,packed,runs,wide,unit)
    previous = torch.load(OUT/cfg.previous/'local.pth',map_location='cpu',weights_only=True)
    if (previous['source']!=signature(net,x) or
            any(not torch.equal(t.cpu(),q) for t,q in zip(basis,previous['basis']))):
        raise ValueError('Different training basis.')
    V = train(objective,edges,wall,True,180).double()
    n = info['inactive']
    ties = tie_walls(wall,n,base,net,basis,runs,unit)
    labels = wide[2]
    old = margin(roots[1],labels).amin(1)>0
    weights,items = {},[]
    for tag,limits in [('penalty',None),('ordered',wall),('tie',ties),('release',restrict(wall,n))]:
        W = V
        if limits is not None:
            H,factor = project(limits,V,cycles=80)
            if factor<=0:
                raise ValueError('Singular projection.')
            W,_ = local(limits,(H/factor).clamp(-1.,1.))
            if (residual(limits,W)>1.e-10).any():
                raise ArithmeticError('Invalid projection.')
        if tag=='ordered':
            torch.testing.assert_close(previous['weights'][tag].to(W),W,rtol=1.e-6,atol=1.e-8)
        curr = margin(apply(roots,W),labels).amin(1)>0
        rec = dict(tag=tag,walls=0 if limits is None else len(limits[0]),
                   inactive=int((residual(restrict(wall,n),W)>1.e-10).sum()),
                   contact=int((residual(wall,W)[n:]>1.e-10).sum()),
                   retained=float(W.norm()/V.norm().clamp_min(1.e-12)),
                   live=int(curr.sum()),added=int((curr&~old).sum()),removed=int((old&~curr).sum()),
                   **diagnostics(apply(edges,W.float())))
        print(rec,flush=True)
        if limits is not None and rec['added']:
            raise ArithmeticError('New collision on training screen.')
        items.append(rec)
        weights[tag] = W.cpu()
    model = attach(base,net,(*basis,weights['release']))
    d = base.moe.experts[0].encoder(encode(base,packed[0][:3])).size(1)
    params,stat = adjust(base,model,runs,unit,d=d)
    end = calibrate(base,model,params)
    live = margin(raw_scores(end,wide[0]).view_as(roots[1]),labels).amin(1)>0
    stat.update(live=int(live.sum()),added=int((live&~old).sum()),removed=int((old&~live).sum()))
    table(folder/'paths.csv',items)
    table(folder/'refit.csv',[stat])
    torch.save(dict(source=previous['source'],basis=previous['basis'],weights=weights,
                    calib=tuple(q.cpu() for q in params)),folder/'release.pth')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('routes','calib','search','previous'):
        p.add_argument('--'+key,required=True)
    run(options(p))
