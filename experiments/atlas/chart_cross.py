"""Compare smoother charts and more observations from the original training window."""
import copy
import math
import torch

from chart_guard import guard,system
from chart_regression import regress,install
from pilot import neighbors
from readout_pool import supplement
from verify import encode
import step_eval
import step_probe


def chords(x,A,residual,radius):
    """Prioritize the observed secants whose current residual slope is close to one."""
    if len(x)<2:
        return []
    j = neighbors(x,min(12,len(x)-1))
    i = torch.arange(len(x),device=x.device)[:,None].expand_as(j)
    i,j = torch.unique(torch.stack((i,j),2).flatten(0,1).sort(1).values,dim=0).T
    dist = (x[i]-x[j]).norm(dim=1)
    use = dist>1.e-10*radius
    i,j,d = i[use],j[use],dist[use,None]
    a,r = (A[i]-A[j])/d,(residual[i]-residual[j])/d
    w = (.1+(r.norm(dim=1)/.9).clamp_max(2.).square())
    return [(a,r,w*((.06*radius)**2*len(x))/w.sum().clamp_min(1.))]


@torch.no_grad()
def variants(net,x,extra):
    base = copy.deepcopy(net).double().eval()
    count = len(x)
    radius = float((x-x.mean(0)).double().norm()/len(x)**.5)
    points = torch.cat((x,extra)).double()
    h = torch.cat([encode(base,u) for u in points.split(512)])
    logits = base.moe.gate(h)
    use = logits.amax(1,keepdim=True)-logits<.5
    models = dict(base=net)
    maps = {'coarse':[],'more':[],'chord':[]}
    records = []
    for k,e in enumerate(base.moe.experts):
        ids = torch.where(use[:,k])[0]
        n = int((ids<count).sum())
        u = points[ids]
        f,z = e(h[ids])
        err = base.autoencoder.decode(f)-u
        # Freeze the entire basis before inspecting additional points.
        local = regress(z[:n],err[:n],1,max(32,math.ceil(6*n/64)),max_centers=64)
        A = local.design(z) if len(local.c) else z.new_zeros(len(z),0)
        for tag,layers in maps.items():
            end = n if tag=='coarse' else len(ids)
            layer = copy.deepcopy(local)
            fraction = 0.
            if len(local.c):
                jets = chords(u,A,err,radius) if tag=='chord' else []
                G,H = system(A[:end],err[:end],u.new_ones(end),jets)
                W,fraction = guard(u[:n],A[:n],err[:n],G,H,radius)
                layer.coef.copy_(W.reshape_as(layer.coef))
            layers.append(layer)
            records.append(dict(tag=tag,expert=k,n=n,expanded=end,centers=len(local.c),
                                alpha=fraction,before=float(err[:n].norm()),
                                after=float((err[:n]+layer(z[:n])).norm())))
    for tag,layers in maps.items():
        models[tag] = install(net,layers,x.size(1))
    return models,records


def run(cfg):
    def build(net,x):
        extra,n,seen = supplement(cfg,x)
        print('pool',n,seen,len(extra),flush=True)
        return variants(net,x,extra)
    step_eval.run(cfg,build)
    if not cfg.sample:
        step_probe.run(cfg,build)


if __name__=='__main__':
    run(step_eval.arguments())
