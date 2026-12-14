"""Constrain time-adjacent chart transitions using only the original training window."""
import copy
import math
import torch

from chart_guard import guard,system
from chart_regression import regress,install
from chord_check import bursts
from coverage_probe import checkpoint,pde
from manifolds.lorenz import generate_training_data
from verify import encode
import step_eval
import step_probe


def training(cfg,x):
    if cfg.name=='ks':
        meta = pde.load_data('ks')
        states = checkpoint(cfg.source/'log/ks/x64_z64/seed1/normalization.pth')
        tracks = [meta['train'],bursts(pde.RAW,meta['split_ranges']['train'],meta['dt'])]
        tracks = [(v-states['center'])/states['scale'] for v in tracks]
    else:
        tracks = [generate_training_data()['train']]
    return archive(x,tracks)


def archive(x,tracks):
    """Map all training tracks onto unique samples, preserving the original indices."""
    blocks = [x.cpu()]+[v.flatten(0,1).cpu() for v in tracks]
    obs,index = torch.unique(torch.cat(blocks),dim=0,return_inverse=True)
    old,*ids = index.split([len(v) for v in blocks])
    if not torch.isin(old,torch.cat(ids)).all():
        raise ValueError('Missing training observations.')
    links = []
    for u,v in zip(ids,tracks):
        a = u.reshape(v.shape[:2])
        links.append(torch.stack((a[:,:-1],a[:,1:]),2).flatten(0,1))
    return obs.to(x),old.to(x.device),torch.cat(links).to(x.device)


def crossing(logits,links,k):
    """Return the two endpoints of every observed switch involving expert k."""
    a,b = links.T
    owner = logits.argmax(1)
    selected = (owner[a]==k)^(owner[b]==k)
    return links[selected]


def boost(G,H,A,err,x,pairs,radius,rounds=4):
    """Use fixed temporal chords to correct only excessive residual slopes."""
    if rounds<0:
        raise ValueError('Negative iteration count.')
    if not rounds:
        return G,H
    i,j = pairs.T
    length = (x[i]-x[j]).norm(dim=1)
    valid = length>1.e-10*radius
    i,j,d = i[valid],j[valid],length[valid,None]
    if not len(i):
        return G,H
    C,r = (A[i]-A[j])/d,(err[i]-err[j])/d
    beta = (.06*radius)**2*len(x)/len(C)
    L = G+beta*(C.T@C)
    W = torch.linalg.solve(G,H)
    for _ in range(rounds):
        # Freeze the nearest feasible residual for this round, then refit.
        e = C@W+r
        target = e*(.8/e.norm(dim=1,keepdim=True).clamp_min(.8))-r
        B = H+beta*(C.T@target)
        W = torch.linalg.solve(L,B)
    return L,B


@torch.no_grad()
def variants(net,x,data,bs=64,penalty=None,tags=('dense','edges','slopes')):
    points,old,links = data
    if not torch.equal(points[old],x):
        raise ValueError('Training index mismatch.')
    radius = float((x.double()-x.double().mean(0)).norm()/len(x)**.5)
    base = copy.deepcopy(net).double().eval()
    points = points.double()
    h = torch.cat([encode(base,u) for u in points.split(512)])
    logits = base.moe.gate(h)
    use = logits.amax(1,keepdim=True)-logits<.5
    models,records = dict(base=net),[]
    maps = {key:[] for key in tags}
    for k,e in enumerate(base.moe.experts):
        primary = old[use[old,k]]
        n = len(primary)
        switches = crossing(logits,links,k)
        border = torch.zeros_like(use[:,k])
        border[switches.flatten()] = True
        mask = use[:,k]|border
        nid = mask.long().cumsum(0)-1
        core = nid[primary]
        u = points[mask]
        f,z = e(h[mask])
        err = base.autoencoder.decode(f)-u
        local = regress(z[core],err[core],1,max(32,math.ceil(6*n/bs)),max_centers=bs)
        A = local.design(z) if len(local.c) else z.new_zeros(len(z),0)
        edge_weight = use[mask,k].to(u)+4.*border[mask]
        terms = penalty(base,e,local,u,z,edge_weight,radius) if penalty and len(local.c) else {}
        for tag,layers in maps.items():
            w = use[mask,k].to(u) if tag=='dense' else edge_weight
            layer = copy.deepcopy(local)
            fraction = 0.
            info = {}
            if len(local.c):
                G,H = system(A,err,w,[])
                if penalty:
                    dG,dH,info = terms[tag]
                    G,H = G+dG,H+dH
                if tag=='slopes':
                    pairs = nid[links[mask[links].all(1)]]
                    G,H = boost(G,H,A,err,u,pairs,radius)
                W,fraction = guard(u[core],A[core],err[core],G,H,radius)
                layer.coef.copy_(W.reshape_as(layer.coef))
            layers.append(layer)
            records.append(dict(tag=tag,expert=k,n=n,expanded=int((w>0).sum()),centers=len(local.c),
                                switches=len(switches),alpha=fraction,before=float(err[core].norm()),
                                after=float((err[core]+layer(z[core])).norm()),**info))
    for tag,layers in maps.items():
        models[tag] = install(net,layers,x.size(1))
    return models,records


def run(cfg,**kwargs):
    def build(net,x):
        data = training(cfg,x)
        print('unique observations, original training and links',*[len(a) for a in data],flush=True)
        return variants(net,x,data,**kwargs)
    step_eval.run(cfg,build)
    if not cfg.sample:
        step_probe.run(cfg,build)


if __name__=='__main__':
    run(step_eval.arguments())
