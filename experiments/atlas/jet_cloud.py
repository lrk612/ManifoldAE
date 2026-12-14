"""Fit local inverse derivatives to observation neighborhoods, without time order."""
import copy
import math

import torch

from arc_gate import features
from arc_search import options,tracks
from chart_regression import centers
from chart_step import decode_frame
from connected_fit import inputs
from edge_fit import Shift,interior
from edge_flow import inverse_system,solve
from jet_fit import add,geometry,derivative
from jet_system import jet_inverse
from latent_probe import normalize
from pilot import OUT
from receiver_fit import signature
from report import table
from scale_fit import build
from spatial_fit import margins
from verify import encode


TAGS = ('cloud_value','cloud_plane','cloud_joint')


def frames(x,d,count=16):
    """Use d directions of neighbor displacements with equal local scale."""
    if d<1 or d>min(count,x.size(1),len(x)-1):
        raise ValueError('Too few neighbors or observation channels.')
    vectors,shares = [],[]
    for first in range(0,len(x),384):
        sl = slice(first,first+384)
        dist = torch.cdist(x[sl],x,compute_mode='donot_use_mm_for_euclid_dist')
        dist[:,sl].fill_diagonal_(torch.inf)
        nearest = dist.topk(min(count,len(x)-1),largest=False).indices
        delta = x[nearest]-x[sl,None]
        lam,V = torch.linalg.eigh(delta@delta.transpose(1,2))
        total = lam.clamp_min(0.).sum(1)
        energy = lam[:,-d:]
        valid = energy[:,0]>total*1.e-12
        Q = V[:,:,-d:].transpose(1,2)@delta
        size = (total/(d*delta.size(1))).sqrt()
        tiny = torch.finfo(x.dtype).tiny
        scale = size[:,None]/energy.clamp_min(tiny).sqrt()
        vectors.append(Q*torch.where(valid[:,None],scale,0.)[...,None])
        shares.append(torch.where(valid,energy.sum(1)/total.clamp_min(tiny),0.).clamp(0.,1.))
    return torch.cat(vectors),torch.cat(shares)


def chart(net,k,x,unit):
    h = encode(net,x)
    expert = net.moe.experts[k]
    z = expert.encoder(h)
    d = z.size(1)
    _,W = normalize(x,z)
    inv = torch.linalg.inv(W*unit)
    c = centers(x,192)
    near = torch.cdist(c,x).kthvalue(min(len(x),24),dim=1).values
    spacing = torch.cdist(c,c).kthvalue(min(len(c),2),dim=1).values
    w = torch.maximum(near,spacing).clamp_min(1.e-6/unit)
    A = features(x,c,w)*interior(net.moe.gate(h),k)
    y,T = decode_frame(expert.decoder,expert.encoder.shared,z)
    J = (T@inv.T)*unit
    value = inverse_system(A,J,(y-x)*unit)
    H = .1*(A.T@A)/len(x)
    H.diagonal().add_(1.e-5)
    Q,share = frames(x,d)
    plane = (0.,0.)
    for dx in Q.unbind(1):
        _,(dz,dA) = geometry(net,k,x,dx,c,w)
        _,(dy,dT) = derivative(expert,z,dz)
        plane = add(plane,jet_inverse(A,dA,J,(dT@inv.T)*unit,(dy-dx)*unit))
        H += .5*(dA.T@dA)/len(x)
    for tag,loss in zip(TAGS,(value,plane,add(value,plane))):
        coef = solve(H,loss,(0.,0.),d)@inv
        pred = net.autoencoder.decode(expert.decoder(z+A@coef))
        if not torch.isfinite(pred).all():
            raise ArithmeticError('Invalid local plane update.')
        state = dict(c=c.cpu(),w=w.cpu(),coef=coef.cpu())
        scale = unit/math.sqrt(len(x))
        log = dict(tag=tag,expert=k,d=d,points=len(x),valid=int((share>0).sum()),
                   share=float(share.mean()),rms=float((y-x).norm()*scale),
                   updated=float((pred-x).norm()*scale),change=float((pred-y).norm()*scale))
        yield tag,state,log


@torch.no_grad()
def fit(net,pts,unit):
    mask = margins(net,encode(net,pts))>0
    layers,log = {t:{} for t in TAGS},[]
    for k,use in enumerate(mask.T):
        for tag,state,r in chart(net,k,pts[use],unit):
            layers[tag][k] = state
            log.append(r)
    return layers,log


@torch.no_grad()
def mesh(net,x):
    from observed_step import variants
    base = variants(net,x)[0]['raw_safe'].double()
    unit = math.sqrt(len(x))/float((x-x.mean(0)).norm())
    layers,log = fit(base,x.double(),unit)
    bank = dict(base=base)
    for tag,state in layers.items():
        model = copy.deepcopy(base)
        for k,data in state.items():
            e = model.moe.experts[k]
            e.encoder = Shift(e.encoder,data['c'],data['w'],data['coef'],model.moe.gate,k)
        bank[tag] = model
    return {tag:m.float().to(x.device) for tag,m in bank.items()},log


@torch.no_grad()
def train(cfg):
    if not cfg.train or cfg.sample:
        raise ValueError('Only training points allowed.')
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    raw,_,x,scale,_,ds = inputs(cfg)
    net = build(raw,x,cfg.fit)['base'].double()
    (_,v), = tracks(cfg,x,ds)
    pts = torch.cat([u.flatten(0,1).double() for u in v])
    layers,log = fit(net,pts,scale/math.sqrt(x.size(1)))
    torch.save(dict(layers=layers,signature=signature(net,x),interior=TAGS),folder/'separation.pth')
    table(folder/'cloud.csv',log)


if __name__=='__main__':
    import sys
    if sys.argv[1:2]==['mesh']:
        from direction_mesh import main
        del sys.argv[1]
        main(mesh)
    else:
        train(options())
