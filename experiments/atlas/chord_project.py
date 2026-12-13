"""Adjust only the shared output layer using chord directions and observed constraints."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch

from pilot import OUT, ROOT, save_state
from connected_fit import inputs
from guard import Domains
from chord import ChordBank
from project_last import design, violations, project
from verify import encode
from report import table


def restore(blocks,inv,w,radius,rounds=20):
    """Remember violated balls so fixing one does not repeatedly undo earlier steps."""
    pool = {}
    for step in range(rounds+1):
        bad,error,rho = violations(blocks,w,radius)
        if not bad or step==rounds:
            break
        for a,y,r in bad:
            pool[a.tobytes(),y.tobytes(),r] = a,y,r
        for _ in range(200):
            clean = True
            for a,y,r in pool.values():
                if np.linalg.norm(a@w-y)>r*(1+1.e-8):
                    project(w,inv,a,y,r)
                    clean = False
            if clean:
                break
    return dict(rounds=step,active=len(pool),remaining=len(bad),error=error,rho=rho)


@torch.no_grad()
def directions(net,x):
    """Differences of final features on each anchor and perpendicular foot."""
    h = encode(net,x)
    bank = ChordBank(net,x,h,Domains(net,x,h),'foot',32)
    features = []
    for k,ids,a,b,width,sl in bank.blocks:
        def penultimate(z):
            return net.autoencoder.decoder[:-1](net.moe.experts[k](z)[0])
        features.append(penultimate(bank.h[sl])-penultimate(h[ids])[a])
    length = bank.length.sqrt().numpy()[:,None]
    f = torch.cat(features).numpy()
    return np.column_stack((f/length,np.zeros(len(f)))),(bank.x-x[bank.i]).numpy()/length


def adjust(blocks,inv,w,radius,probes,rounds=20):
    """Attempt one sweep. Real constraints take priority over synthetic probes."""
    if probes is None:
        trial = w.copy()
        info = restore(blocks,inv,trial,radius,rounds)
        return (w if info['remaining'] else trial),info
    f,u = probes
    rho = np.linalg.norm(f@w-u,axis=1)
    trial = w.copy()
    for p in np.flatnonzero(rho>=1):
        # Identical penultimate features cannot be separated by a linear
        # readout. Keep the direction in the statistics and skip its update.
        if np.any(f[p]):
            project(trial,inv,f[p],u[p],.999)
    def shift(delta):
        # The metric sums mean squared changes on clean and noisy features
        # and a small weight penalty. Reserve 10% of the point tolerance.
        return np.sqrt((delta*np.linalg.solve(inv,delta)).sum()/2)/radius
    # No test observation, no gate change. Backtrack if the real constraints
    # cannot be recovered, or the total squared excess on probes increases.
    before = np.maximum(rho-1,0)@np.maximum(rho-1,0)
    for fraction in (1.,.5,.25,.125,.0625,0.):
        out = w+fraction*(trial-w)
        info = restore(blocks,inv,out,radius,rounds)
        if info['remaining']:
            continue
        ratio = np.linalg.norm(f@out-u,axis=1)
        excess = np.maximum(ratio-1,0)
        drift = shift(out-w)
        if excess@excess<=before and drift<=.005:
            info.update(fraction=fraction,n=len(f),before=int((rho>=1).sum()),
                        after=int((ratio>=1).sum()),peak=float(rho.max()),
                        final=float(ratio.max()),drift=drift)
            return out,info
    raise ValueError('The supplied model must already pass the observed constraints.')


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    if dest.exists():
        raise FileExistsError(dest)
    net,state,x,_,ts,_ = inputs(cfg)
    model = copy.deepcopy(net).cpu().double()
    x = x.cpu().double()
    radius = float((x-x.mean(0)).square().sum(1).mean().sqrt())
    blocks,inv = design(model,x,ts,noisy=not cfg.observed_only)
    layer = model.autoencoder.decoder[-1]
    initial = np.vstack((layer.weight.numpy().T,layer.bias.numpy()))
    probes = None if cfg.observed_only else directions(model,x)
    w,info = adjust(blocks,inv,initial,radius,probes,cfg.rounds)
    change = np.linalg.norm(w-initial)/np.linalg.norm(initial)
    last = net.autoencoder.decoder[-1]
    last.weight.copy_(torch.from_numpy(w[:-1].T))
    last.bias.copy_(torch.from_numpy(w[-1]))
    dest.mkdir(parents=True)
    mode = 'observed' if cfg.observed_only else 'chord'
    params = dict(mode=mode,start=cfg.start,remaining=info['remaining'])
    save_state(dest/f'{cfg.name}.pth',dict(state,model=net.state_dict(),guard=params))
    row = dict(name=cfg.name,K=net.moe.n_experts,**params,change=change,limit=cfg.rounds)
    row.update(info)
    print(row,flush=True)
    table(dest/'projection.csv',[row])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=['ks','lorenz'])
    p.add_argument('tag')
    p.add_argument('start')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--observed-only',action='store_true')
    p.add_argument('--rounds',type=int,default=20)
    p.set_defaults(device='cpu')
    torch.set_num_threads(1)
    run(p.parse_args())
