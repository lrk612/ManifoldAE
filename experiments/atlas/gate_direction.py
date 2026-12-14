"""Fit a vector correction to each chart using the frozen gate's local boundary normals."""
import copy
import math

import torch

from chart_regression import Regression,install,regress
from connected_fit import inputs
from pilot import OUT
from report import table
import scale_data
from scale_eval import options,run
from scale_fit import build,identity
from spatial_fit import margins
from verify import encode


TAGS = ('residual','normal','twice')


def solve(A,chol,index,unit,rhs):
    """Minimum-change regression in the training metric, via the active constraints' Gram matrix."""
    if not len(index):
        return A.new_zeros(A.size(1),unit.size(1))
    a = A[index]
    V = torch.cholesky_solve(a.T,chol)
    K = (a@V)*(unit@unit.T)
    K.diagonal().add_(.01*K.diagonal().mean().clamp_min(1.e-12))
    dual = torch.linalg.solve(K,rhs)
    step = V@(dual[:,None]*unit)
    if not torch.isfinite(step).all():
        raise ArithmeticError('Nonfinite correction.')
    return step


def target(net,x,y,want):
    """Find overlap deficits and their unit directions in observation space."""
    gap = want-margins(net,encode(net,y))
    index,j = torch.where((want>0)&(gap>0))
    if not len(j):
        return index,y[:0],y[:0],gap[index,j]
    with torch.enable_grad():
        v = y[index].detach().requires_grad_(True)
        margin = margins(net,encode(net,v)).gather(1,j[:,None])
        grad, = torch.autograd.grad(margin.sum(),v)
    res = x[index]-y[index]
    g,r = grad.norm(dim=1),res.norm(dim=1)
    if not torch.isfinite(r+g).all():
        raise ValueError('Invalid normal.')
    keep = (g>1.e-12)&(r>1.e-12)
    step = torch.minimum(gap[index,j]/g.clamp_min(1.e-12),r)
    return (index[keep],grad[keep]/g[keep,None],res[keep]/r[keep,None],step[keep])


@torch.no_grad()
def fit(ref,x):
    net = copy.deepcopy(ref).double().eval()
    x = x.double()
    h = torch.cat([encode(net,v) for v in x.split(512)])
    margin = margins(net,h)
    use = margin>0
    maps = {t:[] for t in TAGS}
    log = []
    for k,e in enumerate(net.moe.experts):
        ids = use[:,k]
        u,m = x[ids],margin[ids]
        f,z = e(h[ids])
        y = net.autoencoder.decode(f)
        local = regress(z,z[:,:1],1,max(32,math.ceil(6*len(z)/64)),max_centers=64)
        if not len(local.c):
            raise ValueError('Need more training sites for a local basis.')
        A = local.design(z)
        G = A.T@A
        G.diagonal().add_(.01*G.diagonal().mean().clamp_min(1.e-8))
        chol = torch.linalg.cholesky(G)
        # Only shared observations supply targets. Preserve half the original positive margin.
        want = .5*m.clamp_min(0.)*((m>0).sum(1)>1)[:,None]
        idx,n,v,b = target(net,u,y,want)
        W = solve(A,chol,idx,n,b)
        idx2,n2,_,b2 = target(net,u,y+A@W,want)
        solutions = dict(residual=solve(A,chol,idx,v,b),normal=W,
                         twice=W+solve(A,chol,idx2,n2,b2))
        truth = want>0
        truth[:,k] = False
        old = margins(net,encode(net,y))<=0
        for tag,coef in solutions.items():
            layer = copy.deepcopy(local)
            layer.coef = coef.reshape(len(local.c),-1,x.size(1))
            maps[tag].append(layer)
            displacement = layer(z)
            new = margins(net,encode(net,y+displacement))<=0
            log.append(dict(tag=tag,expert=k,n=len(u),centers=len(layer.c),constraints=len(idx),
                            second=len(idx2) if tag=='twice' else 0,pairs=int(truth.sum()),
                            outside=int((old&truth).sum()),lost=int((truth&~old&new).sum()),
                            rescued=int((truth&old&~new).sum()),max_shift=float(displacement.norm(dim=1).max())))
        print(k,len(u),len(idx),len(idx2),[r['outside']+r['lost']-r['rescued'] for r in log[-3:]],flush=True)
    return maps,log


@torch.no_grad()
def calibrate(cfg):
    net,_,x,_,_,_ = inputs(cfg)
    ref = build(net,x,cfg.fit)['base']
    tracks = scale_data.training(cfg,x,tracks_only=True)
    observations = torch.unique(torch.cat([v.flatten(0,1) for v in tracks]),dim=0).to(x)
    maps,log = fit(ref,observations)
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    table(dest/'normal.csv',log)
    states = {key:[m.cpu().state_dict() for m in layers] for key,layers in maps.items()}
    torch.save(dict(digest=identity(ref,x),maps=states),dest/'normals.pth')


def prepare(cfg,models,x):
    cache = torch.load(OUT/cfg.weights/'normals.pth',map_location='cpu',weights_only=True)
    ref = models['base']
    if identity(ref,x)!=cache['digest']:
        raise ValueError('Different gate, chart or training order.')
    out = dict(base=ref)
    for tag in TAGS:
        layers = [Regression(**{k:v.to(x.device) for k,v in state.items()},degree=1)
                  for state in cache['maps'][tag]]
        out[tag] = install(ref,layers,x.size(1))
    return out


if __name__=='__main__':
    cfg = options(spatial=True)
    if cfg.weights:
        run(cfg,prepare)
    else:
        calibrate(cfg)
