"""Constrain chart regression using only training points, tangents and secants."""
import copy
import math
import torch

from chart_regression import regress,install
from pilot import neighbors
from readout_linear import frame
from verify import encode


def distance(x):
    return torch.cdist(x,x,compute_mode='donot_use_mm_for_euclid_dist')


def guard(x,A,residual,G,H,radius,rounds=5):
    """Correct overextended secants, then intersect the proposal with all constraints."""
    if not math.isfinite(radius) or radius<=0:
        raise ValueError('Expected a positive training radius.')
    if not all(torch.isfinite(v).all() for v in (x,A,residual,G,H)):
        raise ValueError('Nonfinite guard input.')
    if not len(x) or not A.size(1):
        return torch.zeros_like(H),0.
    dx = distance(x)
    nonzero = dx>1.e-12
    limit = torch.where(nonzero,dx,torch.inf)
    original = distance(residual)/limit
    # The unmodified point or pair remains feasible even for an imperfect chart.
    bound = torch.maximum(.97+.03*original,original)
    bound_x = torch.maximum(residual.norm(dim=1),x.new_full((len(x),),.0499*radius))
    W = torch.linalg.solve(G,H)
    for step in range(rounds):
        y = residual+A@W
        ratio = distance(y)/limit
        excess,j = (ratio-bound).max(1)
        i = torch.where(excess>0)[0]
        bad = torch.where(y.norm(dim=1)>bound_x)[0]
        if not len(i)+len(bad):
            break
        # One most violated direction per training point, in observation units.
        j = j[i]
        pair = (A[i]-A[j])/dx[i,j,None]
        err = (y[i]-y[j])/dx[i,j,None]
        target = pair@W-err*(1.-.94/err.norm(dim=1,keepdim=True))
        if len(bad):
            point = A[bad]/radius
            dest = point@W-(y[bad]/radius)*(1.-.047*radius/y[bad].norm(dim=1,keepdim=True))
            pair,target = torch.cat((pair,point)),torch.cat((target,dest))
        strength = (.03*radius)**2*len(x)/len(pair)
        G = G+strength*(pair.T@pair)
        H = H+strength*(pair.T@target)
        W = torch.linalg.solve(G,H)

    # A norm of an affine path is convex. For a violating row solve the
    # quadratic on the segment from zero correction to the new prediction.
    shift = A@W
    end = residual+shift
    i,j = torch.where(torch.triu(distance(end)/limit>bound,diagonal=1))
    bad = torch.where(end.norm(dim=1)>bound_x)[0]
    alpha = 1.
    if len(i)+len(bad):
        start = torch.cat((residual[i]-residual[j],residual[bad]))
        step = torch.cat((shift[i]-shift[j],shift[bad]))
        size = torch.cat((bound[i,j]*dx[i,j],bound_x[bad]))
        a = step.square().sum(1)
        b = (start*step).sum(1)
        c = (size.square()-start.square().sum(1)).clamp_min(0.)
        root = (b.square()+a*c).sqrt()
        t = torch.where(b>0,c/(root+b).clamp_min(1.e-30),(root-b)/a.clamp_min(1.e-30))
        alpha = .999*min(1.,max(0.,float(t.min())))
    error = residual+alpha*shift
    if not torch.isfinite(error).all():
        raise ValueError('Nonfinite guarded solution.')
    if (distance(error)/limit>bound+1.e-7).any() or (error.norm(dim=1)>bound_x+1.e-8*radius).any():
        raise ValueError('Secant guard failed.')
    return W*alpha,alpha


def system(A,residual,weight,derivatives):
    G = A.T@(weight[:,None]*A)
    H = -A.T@(weight[:,None]*residual)
    for dA,dr,w in derivatives:
        G += dA.T@(dA*w[:,None])
        H -= dA.T@(dr*w[:,None])
    G.diagonal().add_(.01*G.diagonal().mean().clamp_min(1.e-8))
    return G,H


def span_rows(fn,x,span,weight,radius,d):
    # One JVP per direction. Accumulate small matrices rather than retain the
    # product of point count, span dimension and local basis size.
    G,H = 0.,0.
    w = (radius**2/d)*weight[:,None]
    for v in span:
        a,r = torch.func.jvp(fn,(x,),(v.expand_as(x),))[1]
        aT = (a*w).T
        G = G+aT@a
        H = H-aT@r
    return G,H


@torch.no_grad()
def build(net,x,span_modes=None):
    base = copy.deepcopy(net).double().eval()
    x = x.double()
    radius = float((x-x.mean(0)).norm()/len(x)**.5)
    span,b,keep = frame(x,2)
    tangent = b@span
    h = encode(base,x)
    logits = base.moe.gate(h)
    use = logits.amax(1,keepdim=True)-logits<.5
    owners = logits.argmax(1)
    wide = use.clone().scatter_(1,owners[neighbors(x,8)],True)
    models = dict(base=net)
    maps = {key:[] for key in span_modes} if span_modes else {'value':[],'jet':[]}
    records = []
    for k,e in enumerate(base.moe.experts):
        ids = torch.where(wide[:,k])[0]
        core = use[ids,k]
        u = x[ids]
        f,z = e(h[ids])
        residual = base.autoencoder.decode(f)-u
        local = regress(z[core],residual[core],1)
        if not len(local.c):
            for tag in maps:
                maps[tag].append(local)
                records.append(dict(tag=tag,expert=k,n=int(core.sum()),expanded=len(ids),
                                    centers=0,alpha=0.,before=float(residual[core].norm()),
                                    after=float(residual[core].norm())))
            continue
        values = local.design(z)
        weights = torch.where(core,1.,.15).to(u)
        jets = []
        def fn(y):
            f,z = e(encode(base,y))
            return local.design(z),base.autoencoder.decode(f)-y
        if span_modes:
            L,B = span_rows(fn,u,span,weights,radius,z.size(1))
        else:
            for j,v in enumerate(tangent[ids].unbind(1)):
                dA,dr = torch.func.jvp(fn,(u,),(v,))[1]
                w = weights*keep[ids,j]*(.025*radius)**2/keep[ids].sum(1).clamp_min(1)
                jets.append((dA,dr,w))
        for tag in maps:
            G,H = system(values,residual,weights,jets if tag=='jet' else [])
            if span_modes:
                scale,goal = span_modes[tag]
                G += scale**2*L
                if goal=='inverse':
                    H += scale**2*B
                elif goal!='drift':
                    raise ValueError('Unknown derivative target.')
            layer = copy.deepcopy(local)
            W,fraction = guard(u[core],values[core],residual[core],G,H,radius)
            layer.coef.copy_(W.reshape_as(layer.coef))
            maps[tag].append(layer)
            records.append(dict(tag=tag,expert=k,n=int(core.sum()),expanded=len(ids),
                                centers=len(local.c),alpha=fraction,before=float(residual[core].norm()),
                                after=float((residual[core]+layer(z[core])).norm())))
    for k,layers in maps.items():
        models[k] = install(net,layers,x.size(1))
    return models,records


if __name__=='__main__':
    import step_eval
    import step_probe
    cfg = step_eval.arguments()
    step_eval.run(cfg,build)
    if not cfg.sample:
        step_probe.run(cfg,build)
