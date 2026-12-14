"""Learn decoder corrections at overlapping observations, leaving routing and codes fixed."""
import argparse
import copy
import math

import torch

from arc_search import options,tracks
from chart_regression import install
from connected_fit import inputs
from landing_check import locations
from pilot import OUT
from receiver_fit import signature
from report import table
from scale_fit import build
from segment_select import load as routed
from verify import encode
from weld_system import Residual,basis,coupling,directions,moments,solve,system


TAGS = ('fit','position','align','plane')


def source(cfg):
    raw,_,x,scale,ts,ds = inputs(cfg)
    model = build(raw,x,cfg.fit)['base'].double().eval()
    net = routed(model,x,cfg.routes,cfg.calib)['normal']
    return net.requires_grad_(False),x,scale,ts,ds


def samples(net,runs):
    train = torch.cat([u.flatten(0,1) for u in runs])
    groups = []
    for path in runs:
        for kind,x,i,j in locations(net,path):
            take = i<j
            groups.append((x[take],torch.stack((i[take],j[take]),1),kind=='tie'))
    if not groups:
        raise ValueError('No training overlap or visible switch.')
    pts = torch.cat([x for x,_,_ in groups])
    pair = torch.cat([k for _,k,_ in groups])
    tie = torch.cat([x.new_full((len(x),),flag,dtype=torch.bool) for x,_,flag in groups])
    # Equal total weight for tied and shared observations when both exist.
    weight = torch.where(tie,1./tie.sum().clamp_min(1),1./(~tie).sum().clamp_min(1)).to(pts)
    return train,pts,pair,tie,weight/weight.sum()


def prepare(net,train,pts,pair,count):
    h = torch.cat([encode(net,x) for x in train.split(1024)])
    prior = torch.cat([net.moe.gate(a) for a in h.split(512)])
    domain = (prior.amax(1,keepdim=True)-prior)<.5
    h_pair = encode(net,pts)
    systems = []
    for k,e in enumerate(net.moe.experts):
        take = domain[:,k]
        if not take.any():
            raise ValueError('Empty chart.')
        z = e.encoder(h[take])
        where,side = torch.where(pair==k)
        model = basis(z,e.encoder(h_pair[where]) if len(where) else z[:0],train.size(1),count)
        y = net.autoencoder.decode(e.decoder(z))
        systems.append((model,z,train[take],y,where,side))
    return systems


def contacts(net,systems,pts,axis=None):
    width = sum(len(m.c) for m,*_ in systems)
    F = pts.new_zeros(len(pts),2,width)
    R = pts.new_empty(len(pts),2,pts.size(1))
    start = 0
    for e,(layer,_,_,_,idx,side) in zip(net.moe.experts,systems):
        stop = start+len(layer.c)
        def outputs(u):
            z = e.encoder(encode(net,u))
            return layer.design(z),net.autoencoder.decode(e.decoder(z))-u
        for r,b in zip(idx.split(1024),side.split(1024)):
            if not len(r):
                continue
            if axis is None:
                a,v = outputs(pts[r])
            else:
                _,(a,v) = torch.func.jvp(outputs,(pts[r],),(axis[r],))
            F[r,b,start:stop] = a
            R[r,b] = v
        start = stop
    return F,R


def point_loss(systems,train):
    H,g = system([len(m.c) for m,*_ in systems],train)
    n = sum(len(z) for _,z,*_ in systems)
    start = 0
    for layer,z,x,y,_,_ in systems:
        take = slice(start,start+len(layer.c))
        M,b = moments(layer.design(z),y-x,x.new_full((len(x),),1./n))
        H[take,take] += 1.1*M
        g[take] += b
        start = take.stop
    return H,g


def coefficients(net,systems,train,pts,weight):
    data = point_loss(systems,train)
    pair = coupling(*contacts(net,systems,pts),weight,1.)
    result = dict(fit=solve(data),position=solve(data,pair))
    d = systems[0][1].size(1)
    if any(z.size(1)!=d for _,z,*_ in systems):
        raise ValueError('All charts must use the specified intrinsic dimension.')
    agree,anchor = [],[]
    for axis in directions(train,pts,d).unbind(1):
        F,R = contacts(net,systems,pts,axis)
        agree.append(coupling(F,R,weight,0.))
        anchor.append(coupling(F,R,weight,1.))
    result['align'] = solve(data,pair,*agree)
    result['plane'] = solve(data,pair,*anchor)
    return result


def layers(systems,coef):
    maps = [copy.deepcopy(m) for m,*_ in systems]
    for layer,block in zip(maps,coef.split([len(m.c) for m in maps])):
        layer.coef.copy_(block)
    return maps


@torch.no_grad()
def fit(net,runs,unit,count=96):
    train,pts,pair,tie,weight = samples(net,runs)
    systems = prepare(net,train,pts,pair,count)
    coefs = coefficients(net,systems,train,pts,weight)
    models,records = {},[]
    for tag,coef in coefs.items():
        maps = layers(systems,coef)
        models[tag] = maps
        for k,(layer,(_,z,x,y,idx,_)) in enumerate(zip(maps,systems)):
            delta = layer(z)
            rms = lambda u:float(u.norm()*unit/math.sqrt(len(u)))
            records.append(dict(tag=tag,expert=k,n=len(x),d=z.size(1),centers=len(layer.c),
                                contacts=len(idx),ties=int(tie[idx].sum()),change=rms(delta),
                                before=rms(y-x),after=rms(y+delta-x)))
        print(tag,len(pts),int(tie.sum()),flush=True)
    return models,records


def saved(base,x,models):
    return dict(source=signature(base,x),maps={t:[{k:v.cpu() for k,v in m.state_dict().items()}
               for m in layers] for t,layers in models.items()})


def restore(base,x,folder):
    data = torch.load(OUT/folder/'maps.pth',map_location='cpu',weights_only=True)
    if data['source']!=signature(base,x):
        raise ValueError('Wrong source chart weights or training observations.')
    return {t:[Residual(**{k:v.to(x.device) for k,v in m.items()}) for m in layers]
            for t,layers in data['maps'].items()}


def bank(base,maps):
    return dict(base=base,**{t:install(base,corrections,corrections[0].coef.size(1))
                            for t,corrections in maps.items()})


def config(p=None):
    if p is None:
        p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--routes',required=True)
    p.add_argument('--calib',required=True)
    return options(p)


@torch.no_grad()
def run(cfg):
    if not cfg.train or cfg.sample:
        raise ValueError('Only fit on training observations.')
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    net,x,scale,_,ds = source(cfg)
    (_,v), = tracks(cfg,x,ds)
    maps,rows = fit(net,[p.double() for p in v],scale/math.sqrt(x.size(1)))
    torch.save(saved(net,x,maps),folder/'maps.pth')
    table(folder/'fit.csv',rows)


if __name__=='__main__':
    run(config())
