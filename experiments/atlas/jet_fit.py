"""Use estimated time derivatives to train chart interiors with the inverse frozen."""
import argparse
import math

import torch

from arc_gate import features
from arc_search import options,pack,tracks
from chart_step import decode_frame
from connected_fit import inputs
from edge_fit import interior
from edge_flow import inverse_system,neighbors,solve,speed,velocity_system
from jet_paths import evaluate,stencil
from jet_plane import transverse
from jet_system import jet_inverse
from latent_probe import normalize
from pilot import OUT
from receiver_fit import signature
from report import table
from scale_fit import build
from spatial_fit import margins
from verify import encode


TAGS = ('field','tangent','coupled','anchor')
PLANE = ('cross','plane','plane_anchor')


def geometry(net,k,x,dx,c,w):
    def location(u):
        h = encode(net,u)
        A = features(u,c,w)*interior(net.moe.gate(h),k)
        return net.moe.experts[k].encoder(h),A
    return torch.func.jvp(location,(x,),(dx,))


def derivative(expert,z,dz):
    def inverse(q):
        return decode_frame(expert.decoder,expert.encoder.shared,q)
    return torch.func.jvp(inverse,(z,),(dz,))


def add(a,b):
    return a[0]+b[0],a[1]+b[1]


def fit(net,k,x,ids,mid,vel,unit,basis,plane=False):
    c,w = (basis[key].to(x) for key in ('c','w'))
    expert = net.moe.experts[k]
    h = encode(net,x)
    z = expert.encoder(h)
    mean,W = normalize(x,z)
    W = W*unit
    inv = torch.linalg.inv(W)
    A = features(x,c,w)*interior(net.moe.gate(h),k)
    y,J = decode_frame(expert.decoder,expert.encoder.shared,z)
    old = (y-x)*unit
    data = inverse_system(A,(J@inv.T)*unit,old)
    # Endpoints and midpoint must lie in the same chart. ids are original left frames.
    if not len(ids):
        raise ValueError('No complete time edges in a chart.')
    (u,F),(du,dF) = geometry(net,k,mid,vel,c,w)
    (v,T),(dv,dT) = derivative(expert,u,du)
    torch.testing.assert_close(v,net.autoencoder.decode(expert.decoder(u)))
    torch.testing.assert_close(dv,(T@du[...,None]).squeeze(-1))
    motion = du@W
    graph = neighbors((u-mean)@W,ids)
    field = velocity_system(dF,motion,graph)
    tangent = jet_inverse(F,dF,(T@inv.T)*unit,(dT@inv.T)*unit,(dv-vel)*unit)
    H = .1*(A.T@A)/len(x)+.5*(dF.T@dF)/len(mid)
    H.diagonal().add_(1.e-5)
    zero = (0.,0.)
    terms = dict(field=zero,tangent=tangent,coupled=tangent,anchor=add(tangent,data))
    if plane:
        if z.size(1)!=2:
            raise ValueError('The transverse ablation is defined for d=2.')
        side,share = transverse(mid,vel,ids)
        _,(du2,dF2) = geometry(net,k,mid,side,c,w)
        _,(dv2,dT2) = derivative(expert,u,du2)
        other = jet_inverse(F,dF2,(T@inv.T)*unit,(dT2@inv.T)*unit,(dv2-side)*unit)
        both = add(tangent,other)
        terms = dict(cross=other,plane=both,plane_anchor=add(both,data))

    def rms(a):
        return float(a.norm()/math.sqrt(len(a)))

    for tag in ('base',*terms):
        if tag=='base':
            C = A.new_zeros(len(c),z.size(1))
        else:
            smooth = zero if tag in ('tangent','cross','plane') else field
            C = solve(H,terms[tag],smooth,z.size(1))
        coef = C@inv
        pred = net.autoencoder.decode(expert.decoder(z+A@coef))
        up = u+F@coef
        change = du+dF@coef
        _,rate = torch.func.jvp(lambda a:net.autoencoder.decode(expert.decoder(a)),(up,),(change,))
        if not all(torch.isfinite(d).all() for d in (coef,pred,rate)):
            raise ArithmeticError('Nonfinite time derivative.')
        r = dict(tag=tag,expert=k,points=len(x),edges=len(ids),neighbors=len(graph),
                 change=rms(A@C),drift=rms((pred-y)*unit),error=rms((pred-x)*unit),
                 variation=speed(change@W,graph),speed=rms(change@W),
                 observed=rms(vel*unit),tangent=rms((rate-vel)*unit))
        if plane:
            _,dy = torch.func.jvp(lambda a:net.autoencoder.decode(expert.decoder(a)),(up,),(du2+dF2@coef,))
            r.update(cross=rms((dy-side)*unit),share=float(share.mean()),valid=int((share>0).sum()))
        yield tag,dict(c=c.cpu(),w=w.cpu(),coef=coef.cpu()),r


@torch.no_grad()
def train(cfg):
    if not cfg.train or cfg.sample:
        raise ValueError('Expected training trajectories.')
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    raw,_,x,scale,_,ds = inputs(cfg)
    net = build(raw,x,cfg.fit)['base'].double()
    (_,v), = tracks(cfg,x,ds)
    pts,ids,_ = pack([a.double() for a in v])
    mid,vel = evaluate(stencil(pts,ids,cfg.degree),.5)
    support = margins(net,encode(net,pts))>0
    valid = support[ids]&support[ids+1]&(margins(net,encode(net,mid))>0)
    saved = torch.load(OUT/cfg.original/'separation.pth',map_location='cpu',weights_only=True)
    original = saved['layers']['inner']
    if saved['signature']!=signature(net,x) or set(original)!=set(range(support.size(1))):
        raise ValueError('Changed input or missing reference fit.')
    tags = PLANE if cfg.plane else TAGS
    layers,log = {t:{} for t in tags},[]
    unit = scale/math.sqrt(x.size(1))
    for k,take in enumerate(support.T):
        use = valid[:,k]
        for tag,state,r in fit(net,k,pts[take],ids[use],mid[use],vel[use],unit,original[k],cfg.plane):
            if tag!='base':
                layers[tag][k] = state
            log.append(dict(degree=cfg.degree,**r))
            print(k,tag,r['edges'],*[round(r[f],6) for f in ('error','variation','tangent')],flush=True)
    torch.save(dict(layers=layers,signature=signature(net,x),interior=tags),folder/'separation.pth')
    table(folder/'jet.csv',log)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original',required=True)
    p.add_argument('--degree',choices=[1,3,5],type=int,default=5)
    p.add_argument('--plane',action='store_true',help='Also estimate a transverse direction.')
    train(options(p))
