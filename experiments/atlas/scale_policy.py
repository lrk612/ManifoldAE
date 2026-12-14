"""Estimate constant residual scales from whole held-out blocks of training data."""
import copy
import math

import torch

from chart_boundary import locate,segments
from chart_tracks import variants
from refit_interval import limit,secants
from scale_jet import terms
from verify import encode


def crossing(u,v):
    # Errors are in units of the 5% tolerance. Keep previously successful
    # ties, and ask how far the correction needs to move to rescue the others.
    a,b = u.norm(dim=1),v.norm(dim=1)
    if not torch.isfinite(a+b).all():
        raise ArithmeticError('Invalid side error.')
    lose = (a<1)&(b>=1)
    gain = (a>1)&(b<1)
    cap = float(limit(u[lose],v[lose]).min()) if lose.any() else 1.
    need = float((1.-limit(v[gain],u[gain])).max()) if gain.any() else 0.
    def boundary(s,t):
        # At unit norm one root is exactly zero. A chord can first go inward.
        d = t-s
        return (-2*(s*d).sum(1)/d.square().sum(1)).clamp(0.,1.)
    mask = (a==1)&(b>1)
    if mask.any():
        cap = min(cap,float(boundary(u[mask],v[mask]).min()))
    mask = (a>1)&(b==1)
    if mask.any():
        need = max(need,float((1.-boundary(v[mask],u[mask])).max()))
    return dict(ties=len(u),tie_cap=cap,need=need)


def tie_points(raw,tracks):
    def scores(x):
        return raw.moe.gate(encode(raw,x))
    for run in tracks:
        path = run.double()
        s = torch.cat([scores(u) for u in path.flatten(0,1).split(512)])
        owner = s.argmax(1).view(path.shape[:2])
        a,b = torch.where(owner[:,:-1]!=owner[:,1:])
        if len(a):
            pair = torch.stack((owner[a,b],owner[a,b+1]),1)
            p,_,visible,_ = locate(scores,segments(path,a,b),pair,'hermite')
            yield p[visible],pair[visible]


@torch.no_grad()
def rows(raw,fit,held,radius):
    model = copy.deepcopy(raw).double()
    corrected = copy.deepcopy(fit).double()
    points = torch.cat([u.flatten(0,1) for u in held]).double()
    h = torch.cat([encode(model,u) for u in points.split(512)])
    logits = model.moe.gate(h)
    use = logits.amax(1,keepdim=True)-logits<.5
    ties = list(tie_points(model,held))
    for k,expert in enumerate(model.moe.experts):
        def path(x,features):
            y,z = expert(features)
            r = model.autoencoder.decode(y)-x
            delta = corrected.moe.experts[k].decoder.correction(z)
            return r,delta
        idx = use[:,k]
        a,d = path(points[idx],h[idx])
        if not torch.isfinite(a+d).all():
            raise ArithmeticError('Invalid cross-fit residuals.')
        pairs = secants(points[idx],a,a+d)
        pt = [p[(ids==k).any(1)] for p,ids in ties]
        u = torch.cat(pt) if pt else points[:0]
        info = dict(ties=0,tie_cap=1.,need=0.)
        if len(u):
            b,v = path(u,encode(model,u))
            info = crossing(b/(.05*radius),(b+v)/(.05*radius))
        yield dict(expert=k,sites=len(a),dot=float((a*d).sum()),square=float(d.square().sum()),
                   **pairs,**info)


def choose(group):
    """Least squares on held-out residuals, with hard priority to the upper bounds."""
    if not group or any(not (0<=r['cap']<=1 and 0<=r['tie_cap']<=1 and 0<=r['need']<=1
                             and r['square']>=0) for r in group):
        raise ValueError('Invalid held-out evidence.')
    den = sum(r['square'] for r in group)
    num = -sum(r['dot'] for r in group)
    if not math.isfinite(den+num) or den<0:
        raise ValueError('Invalid step objective.')
    ls = max(0.,min(1.,num/den)) if den else 0.
    cap = min(min(r['cap'],r['tie_cap']) for r in group)
    need = max(r['need'] for r in group)
    if not 0<=cap<=1 or not 0<=need<=1:
        raise ValueError('Invalid held-out bounds.')
    # A secant on the unit sphere fails the strict test.
    safe = .999*cap if cap<1. or any(r['added'] for r in group) else 1.
    selected = min(safe,max(ls,need))
    return dict(least=ls,screen=selected,cap=cap,need=need,conflict=int(need>safe))


def policies(log,K):
    if K<=0 or len(log)!=2*K:
        raise ValueError('Expected exactly two records per expert.')
    shared = choose(log)
    out = []
    for k in range(K):
        group = [r for r in log if r['expert']==k]
        if len(group)!=2 or {r['fold'] for r in group}!={0,1}:
            raise ValueError('Expected both cross-fit directions.')
        out.append(dict(expert=k,shared=shared['screen'],**choose(group)))
    return out


@torch.no_grad()
def calibrate(raw,folds,radius,tags=('noise_cov','tangent')):
    log = []
    for i,(x,data,held) in enumerate(folds):
        fit,_ = variants(raw,x,data,penalty=terms(raw,data),tags=tags)
        for tag in tags:
            for row in rows(raw,fit[tag],held,radius):
                log.append(dict(tag=tag,fold=i,fit=len(x),**row))
        print('cross-fit',i,len(x),sum(r['sites'] for r in log if r['fold']==i),flush=True)
    return log,{tag:policies([r for r in log if r['tag']==tag],raw.moe.n_experts) for tag in tags}


def scaled(net,scales,key):
    model = copy.deepcopy(net)
    if len(scales)!=model.moe.n_experts:
        raise ValueError('Wrong number of scales.')
    for k,(e,r) in enumerate(zip(model.moe.experts,scales)):
        if r['expert']!=k or not 0<=r[key]<=1:
            raise ValueError('Bad expert order or step size.')
        e.decoder.correction.coef.mul_(r[key])
    return model
