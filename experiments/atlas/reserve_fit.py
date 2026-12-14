"""Learn an inverse for each side of a training collision without changing its code."""
import argparse
import math

import torch

from arc_access import alternatives
from arc_gate import features,risk
from arc_search import options,tracks
from chart_regression import centers,install
from connected_fit import inputs
from patch_capacity import evaluate,floor
from pilot import OUT
from receiver_fit import Extension,load_receivers,signature
from receiver_sites import archive
from report import table
from scale_fit import build
from segment_select import load
from verify import encode


def assign(error,labels):
    """Minimize the worse error, breaking ties by the total error. Only (k,k) is forbidden."""
    _,optimum = floor(error,labels)
    best,j = error.min(2)
    other,i = error.scatter(2,labels[:,None,None].expand(-1,2,1),torch.inf).min(2)
    allowed = torch.maximum(other,best.flip(1))==optimum[:,None]
    cost = (other+best.flip(1)).masked_fill(~allowed,torch.inf)
    side = cost.argmin(1,keepdim=True)
    return j.scatter(1,side,i.gather(1,side))


def kernels(primary,candidates,width,limit=128):
    """Use the training chart to normalize z. Place centers at difficult assigned codes."""
    d = primary.size(1)
    if not len(candidates):
        return Extension(primary.new_zeros(d),torch.eye(d).to(primary),candidates,
                         primary.new_empty(0),primary.new_empty((0,width)))
    ref = primary if len(primary)>d else candidates
    origin = ref.mean(0)
    vals,U = torch.linalg.eigh((ref-origin).T@(ref-origin)/len(ref))
    W = U*vals.clamp_min(max(1.e-10,float(vals[-1])*1.e-7)).rsqrt()
    u = (candidates-origin)@W
    c = centers(u,limit)
    if not len(c):
        c = u[:1]
    pool = torch.cat(((primary-origin)@W,u))
    dist = torch.cdist(c,pool,compute_mode='donot_use_mm_for_euclid_dist')
    w = dist.kthvalue(min(16,len(pool)),dim=1).values.clamp(.02,.5)
    return Extension(origin,W,c,w,c.new_zeros(len(c),width))


def design(layer,z):
    return features((z-layer.mean)@layer.W,layer.c,layer.r)


def step(B,residual,W,target,unit,anchor):
    """Majorize squared distance to each error ball by distance to its current projection."""
    if not len(B):
        return W
    value = B@W
    r = residual-value
    weight = (1.-target/(unit*r.norm(dim=1)).clamp_min(1.e-12)).relu()
    wanted = value+weight[:,None]*r
    return torch.linalg.solve(B.T@B+anchor,B.T@wanted)


def admissible(err,change,radius):
    """Shrink a whole chart update before any old feasible witness is lost."""
    use = (err.norm(dim=1)<=radius)&((err-change).norm(dim=1)>radius)
    if not use.any():
        return 1.
    r,u = err[use],change[use]
    a,b = u.square().sum(1),(r*u).sum(1)
    slack = (radius**2-r.square().sum(1)).clamp_min(0.)
    return float(.999*((b+(b.square()+a*slack).sqrt())/a).clamp(0.,1.).min())


def prepare(model,train,points,labels,unit):
    _,err = alternatives(model,points.view(-1,2,points.size(1)),unit)
    _,bound = floor(err,labels)
    witness = assign(err,labels).flatten()
    difficult = (bound>.043).repeat_interleave(2)
    h = encode(model,train)
    s = torch.cat([model.moe.gate(a) for a in h.split(512)])
    q = torch.cat([encode(model,p) for p in points.split(1024)])
    for k,e in enumerate(model.moe.experts):
        primary = s.amax(1)-s[:,k]<.5
        z = e.encoder(h[primary])
        codes = e.encoder(q)
        layer = kernels(z,codes[(witness==k)&difficult],points.size(1))
        if not len(layer.c):
            yield layer,None
            continue
        A = design(layer,z)
        B = design(layer,codes)
        dr = train[primary]-model.autoencoder.decode(e.decoder(z))
        r = points-model.autoencoder.decode(e.decoder(codes))
        guard = (witness==k)&(bound<=.05).repeat_interleave(2)
        anchor = .5*(A.T@A)
        anchor.diagonal().add_(.05)
        yield layer,(A,B,dr,r,guard,anchor)


@torch.no_grad()
def fit(model,train,points,labels,unit,rounds=12):
    layers,parts = zip(*prepare(model,train,points,labels,unit))
    _,err = alternatives(model,points.view(-1,2,points.size(1)),unit)
    _,initial = floor(err,labels)
    logs = []
    for it in range(rounds+1):
        choice = assign(err,labels).flatten()
        best,bound = floor(err,labels)
        logs.append(dict(iteration=it,bad=int((bound>.05).sum()),uncovered=int((best>.05).sum()),
                         lost=int(((initial<=.05)&(bound>.05)).sum()),worst=float(bound.max())))
        if it==rounds:
            break
        for k,(layer,part) in enumerate(zip(layers,parts)):
            if part is None:
                continue
            A,B,dr,r,guard,anchor = part
            # Reassign both ends together, but never differentiate the discrete choice.
            idx = (choice==k)&((initial>.043).repeat_interleave(2)|guard)
            target = torch.where(guard[idx],.049,.041).to(B)
            W = step(B[idx],r[idx],layer.coef,target,unit,anchor)
            if not torch.isfinite(W).all():
                raise ValueError('Invalid inverse update.')
            layer.coef.copy_(W)
            err[:,:,k] = ((r-B@W).norm(dim=1)*unit).view(-1,2)
    changes,records = [],[]
    for k,(layer,part) in enumerate(zip(layers,parts)):
        factor,shift = 1.,0.
        if part is not None:
            A,B,dr,r,guard,anchor = part
            change = A@layer.coef
            factor = min(admissible(dr,change,.05/unit),
                         admissible(r[guard],B[guard]@layer.coef,.05/unit))
            shift = float(change.norm(dim=1).max()*unit) if len(change) else 0.
        records.append(dict(expert=k,centers=len(layer.c),factor=factor,shift=shift))
        changes.append(factor)
    data = {k:[{name:q.cpu().clone() for name,q in layer.state_dict().items()} for layer in layers]
            for k in ('pair','safe')}
    for state,factor in zip(data['safe'],changes):
        state['coef'].mul_(factor)
    return data,logs,records


def models(base,x,cfg,source):
    start = load(base,x,cfg.routes,cfg.calib)['normal']
    if signature(start,x)!=source['source']:
        raise ValueError('Different training samples or source model.')
    bank = dict(base=base,normal=start)
    frame = load_receivers(base,x,cfg.receivers)['frame']
    frame.moe.gate = start.moe.gate
    bank['frame'] = frame
    for tag,states in source['layers'].items():
        layers = [Extension(**{k:t.to(x.device) for k,t in v.items()}) for v in states]
        bank[tag] = install(start,layers,x.size(1))
    return bank


def options_for(parser):
    for key in ('routes','calib','receivers'):
        parser.add_argument('--'+key,required=True)
    return options(parser)


@torch.no_grad()
def run(cfg):
    if not cfg.train or cfg.sample:
        raise ValueError('Use training observations only.')
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    raw,_,x,scale,_,ds = inputs(cfg)
    base = build(raw,x,cfg.fit)['base'].double().eval().requires_grad_(False)
    start = load(base,x,cfg.routes,cfg.calib)['normal']
    unit = scale/math.sqrt(x.size(1))
    (_,paths), = tracks(cfg,x,ds)
    packed,cache = archive(base,paths,cfg.search,'train')
    points,_,labels = risk(base,packed,cache)
    layers,log,changes = fit(start,packed[0],points,labels,unit)
    state = dict(source=signature(start,x),layers=layers)
    bank = models(base,x,cfg,state)
    blocks = [points.view(-1,2,points.size(1))[labels==k].flatten(0,1)
              for k in range(base.moe.n_experts)]
    results = list(evaluate(bank,blocks,unit))
    for r in results:
        print(r,flush=True)
    if next(r for r in results if r['tag']=='safe')['lost']:
        raise ValueError('An old feasible pair was lost.')
    torch.save(state,folder/'inverse.pth')
    table(folder/'floor.csv',results)
    table(folder/'iterations.csv',log)
    table(folder/'changes.csv',changes)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--search',required=True)
    run(options_for(p))
