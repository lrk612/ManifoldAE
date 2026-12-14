"""Calibrate the existing inverse in code space. No training coordinates at inference."""
import copy

import torch
from torch import nn

import scale_data
from connected_fit import inputs
from pilot import OUT
from report import table
from scale_eval import options,run
from scale_fit import build,identity
from scale_policy import tie_points
from spatial_guard import solve
from verify import encode


TAGS = ('constant','local','protected')


def basis(layer,z):
    """Reuse each fit's centers and length scales, with a normalized partition of unity."""
    if not len(layer.c):
        return layer.c.new_ones((len(z),1))
    x = (z.to(layer.c)-layer.origin)@layer.precondition
    u = (x[:,None]-layer.c)/layer.r[None,:,None]
    return (-.5*u.square().sum(2)).softmax(1)


class Scaled(nn.Module):
    def __init__(self,layer,beta):
        super().__init__()
        if beta.shape!=(max(1,len(layer.c)),) or not ((beta>=0)&(beta<=1)).all():
            raise ValueError('Invalid basis coefficients.')
        self.layer = layer
        self.register_buffer('beta',beta.to(layer.c))

    def forward(self,z):
        a = basis(self.layer,z)@self.beta
        return a[:,None].to(z)*self.layer(z)


def install(ref,weights):
    models = {}
    for tag in TAGS:
        net = copy.deepcopy(ref)
        if len(weights[tag])!=net.moe.n_experts:
            raise ValueError('Incomplete spatial fit.')
        for e,beta in zip(net.moe.experts,weights[tag]):
            e.decoder.correction = Scaled(e.decoder.correction,beta)
        models[tag] = net.eval()
    return models


def margins(net,h):
    logits = net.moe.gate(h)
    return .5-(logits.amax(1,keepdim=True)-logits)


def overlap_caps(net,x,h,y,d,k):
    """Preserve at least half the common positive logit margin in each other chart."""
    truth = margins(net,h)
    truth[:,k] = 0.
    ids = torch.where((truth>0).any(1))[0]
    caps = x.new_ones(len(x))
    if not len(ids):
        return caps,lambda s:(0,0,0,0)
    target = truth[ids]
    def support(u):
        size = 64 if u.size(1)>1024 else len(u)
        return torch.cat([margins(net,encode(net,v)) for v in u.split(size)])
    old = support(y[ids])
    keep = (target>0)&(old>0)
    wanted = .5*torch.minimum(target,old)
    def passed(a,index):
        u = ids[index]
        new = support(y[u]+a[:,None]*d[u])
        return ((new>=wanted[index])|~keep[index]).all(1)
    # Locate the first observed violation. Check the actual fitted displacement separately.
    available = torch.ones(len(ids),device=x.device,dtype=torch.bool)
    for j in range(1,5):
        current = torch.where(available)[0]
        if not len(current):
            break
        idx = current[~passed(x.new_full((len(current),),j/4),current)]
        if len(idx):
            available[idx] = False
            a,b = x.new_full((len(idx),),(j-1)/4),x.new_full((len(idx),),j/4)
            for _ in range(24):
                mid = .5*(a+b)
                ok = passed(mid,idx)
                a,b = torch.where(ok,mid,a),torch.where(ok,b,mid)
            caps[ids[idx]] = .999*a
    def check(s):
        new = support(y[ids]+s[ids,None]*d[ids])
        return (int((target>0).sum()),int(((target>0)&(old<=0)).sum()),
                int((keep&(new<=0)).sum()),int((keep&(new<wanted)).sum()))
    return caps,check


@torch.no_grad()
def fit(ref,adjusted,x,tracks=(),*,iterations=160):
    """Use every original training observation and both sides of visible training ties."""
    base = copy.deepcopy(ref).double().eval()
    full = copy.deepcopy(adjusted).double().eval()
    radius = float((x.double()-x.double().mean(0)).norm()/len(x)**.5)
    ties = list(tie_points(base,tracks))
    points = torch.unique(torch.cat([v.flatten(0,1) for v in tracks]).double(),dim=0) if tracks else x.double()
    h = torch.cat([encode(base,u) for u in points.split(512)])
    use = margins(base,h)>0
    weights = {t:[] for t in TAGS}
    records = []
    for k,e in enumerate(base.moe.experts):
        extra = [p[(ij==k).any(1)] for p,ij in ties]
        crossing = torch.cat(extra) if extra else points[:0]
        u,v = points[use[:,k]],h[use[:,k]]
        n = len(u)
        if not n:
            raise ValueError('Missing chart support.')
        if len(crossing):
            u = torch.cat((u,crossing))
            v = torch.cat((v,encode(base,crossing)))
        f,z = e(v)
        y = base.autoencoder.decode(f)
        layer = full.moe.experts[k].decoder.correction
        B,d = basis(layer,z),layer(z)
        w = u.new_ones(len(u))
        w[n:] = 4.
        caps,check = overlap_caps(base,u,v,y,d,k)
        results = solve(u,y-u,d,B,w,.05*radius,caps,iterations=iterations)
        for tag,(beta,row) in results.items():
            degree,old,lost,failed = check(B@beta)
            if tag=='protected' and failed:
                # A gate can recross between adjacent samples of the search grid.
                beta = torch.zeros_like(beta)
                degree,old,lost,failed = check(B@beta)
                row.update(minimum=0.,mean=0.,maximum=0.,after=row['before'],shrink=0.)
                if failed:
                    raise ArithmeticError('Original membership is not reproducible.')
            weights[tag].append(beta.cpu())
            records.append(dict(tag=tag,expert=k,n=n,centers=len(beta),ties=len(u)-n,
                                caps=int((caps<1.).sum()),ordered=degree,outside=old,lost=lost,
                                reserve_fail=failed,**row))
        print(k,n,len(crossing),[round(r['mean'],4) for r in records[-3:]],flush=True)
    return weights,records


def prepare(cfg,models,x):
    cache = torch.load(OUT/cfg.weights/'steps.pth',map_location='cpu',weights_only=True)
    ref = models['noise_cov']
    if cache['digest']!=identity(ref,x):
        raise ValueError('Different source model or training order.')
    return {**{k:models[k] for k in ('base','noise_cov','screen')},**install(ref,cache['weights'])}


@torch.no_grad()
def calibrate(cfg):
    net,_,x,_,_,_ = inputs(cfg)
    models = build(net,x,cfg.fit)
    tracks = [v.to(x) for v in scale_data.training(cfg,x,tracks_only=True)]
    weights,log = fit(models['base'],models['noise_cov'],x,tracks,iterations=cfg.iterations)
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    table(dest/'strength.csv',log)
    torch.save(dict(digest=identity(models['noise_cov'],x),weights=weights),dest/'steps.pth')


if __name__=='__main__':
    cfg = options(spatial=True)
    if cfg.weights:
        run(cfg,prepare)
    else:
        calibrate(cfg)
