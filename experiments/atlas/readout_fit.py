"""Constrain the final affine map using an unchanged training cover."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch

from pilot import OUT,ROOT,save_state
from connected_fit import inputs
from chord_project import restore
from project_last import design,project,violations
from readout_linear import matrices,noise_rows,fit_system
from report import table


def spectral_rows(m,w,count=24):
    """Find the most expanded residual direction in the observed linear span."""
    span = m['span']
    weight = torch.as_tensor(w,device=span.device)
    for key in ('branches','mixture'):
        a = m[key]
        e = a@weight-span
        gram = (e@e.transpose(1,2)).cpu().numpy()
        eig,u = np.linalg.eigh(gram)
        for i in np.argsort(-eig[:,-1])[:count]:
            if eig[i,-1]<=1.05**2:
                break
            v = torch.as_tensor(u[i,:,-1].copy(),device=a.device)
            yield (v@a[i]).cpu().numpy(),(v@span).cpu().numpy()


def temper(m,w,inv):
    # d is smaller than the linear span: contraction below 1 on every
    # direction cannot hold for a single rank-d reconstruction.
    out = w.copy()
    for _ in range(4):
        cuts = list(spectral_rows(m,out))
        for h,y in cuts:
            if h@inv@h>1.e-12:
                project(out,inv,h,y,1.05)
    return out


def feasible(blocks,inv,w,trial,radius,point,noisy):
    """Guard both actual branches and independent noisy probes at stored precision."""
    def drift(a):
        return np.linalg.norm(a@(u-w))/np.sqrt(len(a))/radius
    for frac in [2.**-i for i in range(10)]+[0.]:
        u = w+frac*(trial-w)
        if frac and max(drift(point),drift(noisy))>.006:
            continue
        if frac:
            restore(blocks,inv,u,radius,rounds=6)
        u = u.astype('float32').astype('float64')
        clean,noise = drift(point),drift(noisy)
        if max(clean,noise)>.005:
            continue
        _,err,rho = violations(blocks,u,radius)
        if err<=.05 and rho<1.:
            return u,dict(fraction=frac,drift=clean,noisy=noise,error=err,rho=rho)
    raise ValueError('Input weights fail the training cover checks.')


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    net,state,x,_,ts,_ = inputs(cfg)
    model = copy.deepcopy(net).double().eval().requires_grad_(False)
    x = x.double()
    radius = float((x-x.mean(0)).square().sum(1).mean().sqrt())
    m = matrices(model,x,2)
    noise = noise_rows(model,x,ts,17)
    hold = noise_rows(model,x,ts,31).cpu().numpy()
    block,_ = design(copy.deepcopy(model).cpu(),x.cpu(),ts,False)
    layer = model.autoencoder.decoder[-1]
    w = torch.cat((layer.weight.T,layer.bias[None]),0)
    init = w.cpu().numpy()
    point = m['point'][0].cpu().numpy()
    common = dict(name=cfg.name,K=net.moe.n_experts,start=cfg.start,n=len(x),
                  rank=len(m['span']),second=int(m['keep'][:,1].sum()),edges=len(m['edge'][0]))
    print(common,flush=True)
    entries = []
    for mode in ('base','value','branch','frozen','full','robust'):
        if mode=='base':
            u = init
            _,err,rho = violations(block,u,radius)
            if err>.05 or rho>=1.:
                raise ValueError(f'Infeasible start {err}, {rho}')
            stats = dict(fraction=0.,drift=0.,noisy=0.,error=err,rho=rho)
        else:
            if mode!='robust':
                trial,inv = fit_system(m,w,noise,radius,mode)
            else:
                trial = temper(m,trial,inv)
            u,stats = feasible(block,inv,init,trial,radius,point,hold)
            last = net.autoencoder.decoder[-1]
            last.weight.copy_(torch.from_numpy(u[:-1].T))
            last.bias.copy_(torch.from_numpy(u[-1]))
            (dest/mode).mkdir()
            save_state(dest/mode/f'{cfg.name}.pth',dict(state,model=net.state_dict(),
                       output_fit=dict(mode=mode,start=cfg.start)))
        a = torch.as_tensor(u,device=x.device)
        for key in ('point','edge','soft','branch','full'):
            f,y = m[key]
            e = (f@a-y).norm(dim=1)
            if key in ('point','edge','soft'):
                e = e/radius
            stats[key+'_rms'] = float(e.square().mean().sqrt()) if len(e) else None
            stats[key+'_max'] = float(e.max()) if len(e) else None
        entries.append(dict(**common,mode=mode,**stats))
        print(mode,*(f'{k}={stats[k]:.6g}' for k in
              ['fraction','drift','noisy','rho','point_rms','edge_max','full_max']),flush=True)
    table(dest/'fit.csv',entries)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('ks','lorenz'))
    p.add_argument('tag')
    p.add_argument('start')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args())
