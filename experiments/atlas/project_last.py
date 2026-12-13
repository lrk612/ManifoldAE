"""Enforce finite training constraints by projecting the shared affine output layer."""
import argparse
import copy
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist
import torch

from pilot import OUT, ROOT, save_state
from connected_fit import inputs
from verify import encode
from learn import experts
from admission import audit
from report import table


def project(w,metric_inv,h,y,radius):
    """Metric projection onto ||h W - y|| <= radius, in place."""
    err = h@w-y
    size = np.linalg.norm(err)
    if size<=radius:
        return
    direction = metric_inv@h
    norm2 = direction@h
    if norm2<=0:
        raise ValueError('Different targets with identical final features.')
    w -= np.outer(direction/norm2,err)*(1.-radius/size)


@torch.no_grad()
def design(net,x,ts,noisy):
    """One design row per candidate membership. Include a bias column."""
    h = encode(net,x)
    scores = net.moe.gate(h)
    mask = scores.amax(1,keepdim=True)-scores < .5
    base = net.autoencoder
    def features(f):
        a = base.decoder[:-1](f)
        return np.column_stack((a.numpy(),np.ones(len(a))))
    blocks = []
    for k,m in enumerate(net.moe.experts):
        use = mask[:,k]
        if not use.any():
            continue
        obs = x[use].numpy()
        left,right = np.triu_indices(len(obs),1)
        blocks.append((features(m(h[use])[0]),obs,left,right,pdist(obs)))
    a = np.vstack([b[0] for b in blocks])
    metric = a.T@a/len(a)
    if noisy:
        rng = torch.Generator().manual_seed(1)
        t = .01+.98*torch.rand((len(x),1),generator=rng,dtype=x.dtype)
        noise = torch.randn(x.shape,generator=rng,dtype=x.dtype)
        v = base.encode(t*x+(1-t)*noise,t)
        gate = net.moe.gate(v).softmax(1)
        u = torch.rand(t.shape,generator=rng,dtype=x.dtype)
        branch = (gate.cumsum(1)<u).sum(1).clamp_max(gate.shape[1]-1)
        f = experts(net.moe,v)[0][torch.arange(len(x)),branch]
        b = features(torch.where(t<ts,v,f))
        metric += b.T@b/len(b)
    return blocks,np.linalg.inv(metric+5.e-5*np.eye(len(metric)))


def violations(blocks,w,radius):
    """Recheck all constraints before each sweep, including previously inactive pairs."""
    checks = []
    err = rho = 0.
    for h,x,i,j,dist in blocks:
        residual = h@w-x
        e = np.linalg.norm(residual,axis=1)/radius
        gap = pdist(residual)
        ratio = np.divide(gap,dist,out=np.zeros_like(gap),where=dist>1.e-12)
        err = max(err,float(e.max()))
        rho = max(rho,float(ratio.max(initial=0.)))
        for a in np.flatnonzero(e>=.0499):
            checks.append((h[a],x[a],.0495*radius))
        for p in np.flatnonzero(ratio>=.9995):
            a,b = i[p],j[p]
            checks.append((h[a]-h[b],x[a]-x[b],.999*dist[p]))
    return checks,err,rho


@torch.no_grad()
def repair(net,x,ts,noisy=False,limit=20):
    """Use training data only. Keep the input weights if no sweep meets the guard."""
    model = copy.deepcopy(net).cpu().double()
    x = x.cpu().double()
    radius = float((x-x.mean(0)).square().sum(1).mean().sqrt())
    blocks,inv = design(model,x,ts,noisy)
    layer = model.autoencoder.decoder[-1]
    initial = np.vstack((layer.weight.numpy().T,layer.bias.numpy()))
    w = initial.copy()
    norm = np.linalg.norm(initial)
    rows = []
    for iteration in range(limit+1):
        constraints,err,rho = violations(blocks,w,radius)
        rows.append(dict(iteration=iteration,remaining=len(constraints),error=err,rho=rho,
                         change=np.linalg.norm(w-initial)/norm if norm else None))
        if not constraints or iteration==limit:
            break
        for h,y,r in constraints:
            project(w,inv,h,y,r)
    if not constraints:
        layer = net.autoencoder.decoder[-1]
        layer.weight.copy_(torch.from_numpy(w[:-1].T))
        layer.bias.copy_(torch.from_numpy(w[-1]))
    return rows


def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    source,state,x,_,ts,_ = inputs(cfg)
    reports = []
    for key in ('clean','noisy'):
        net = copy.deepcopy(source)
        log = repair(net,x,ts,noisy=key=='noisy')
        checks = audit(copy.deepcopy(net).cpu().double(),x.cpu().double(),2)
        passed = sum(r['accepted'] for r in checks)
        print(key,log[-1],'accepted',passed,len(checks),flush=True)
        reports.extend(dict(name=cfg.name,K=len(checks),tag=key,start=cfg.start,
                            final_accepted=passed,**r) for r in log)
        params = dict(mode=key,start=cfg.start,remaining=log[-1]['remaining'])
        folder = dest/key
        folder.mkdir()
        save_state(folder/f'{cfg.name}.pth',dict(state,model=net.state_dict(),guard=params))
    table(dest/'sweeps.csv',reports)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('ks','lorenz'))
    p.add_argument('tag')
    p.add_argument('start')
    p.add_argument('--device',default='cpu')
    p.add_argument('--source',type=Path,default=ROOT)
    torch.set_num_threads(1)
    run(p.parse_args())
