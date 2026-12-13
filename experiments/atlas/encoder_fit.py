"""Fit only the final coordinate map to a frozen decoder's inverse differential."""
import argparse
import copy
from pathlib import Path

import torch

from connected_fit import inputs
from guard import distances
from pilot import OUT,ROOT,save_state
from report import table
from secant_origin import _jacobians
from verify import encode


def equations(a,t,dx):
    """Normal equations for min_W sum_i || T_i W a_i - dx_i ||^2."""
    n,d,p = len(a),t.shape[2],a.shape[1]
    gram = t.transpose(1,2)@t
    cross = (t.transpose(1,2)@dx[...,None]).squeeze(-1)
    # Small coordinate dimension. Avoid an N x D x (d*p) design matrix.
    cov = (gram.flatten(1).T[...,None]*a[None]).transpose(1,2)@a
    cov = cov.view(d,d,p,p).transpose(1,2).reshape(d*p,d*p)
    return cov/n,(cross.T@a).reshape(-1)/n


def solution(conditions,ridge):
    lhs,rhs = conditions
    # Radius of the regularizer follows the typical diagonal of this system.
    scale = lhs.diagonal().mean().clamp_min(1.e-16)
    return torch.linalg.solve(lhs+ridge*scale*torch.eye(len(lhs),device=lhs.device,
                                                       dtype=lhs.dtype),rhs)


def valid(obs,rec,radius,dist):
    r = rec-obs
    error = r.norm(dim=1).max()/radius
    rho = (distances(r)/dist).max()
    return float(error),float(rho)


def update(a,t,obs,rec,basis,df,w,radius,mode,ridge,noisy=None):
    """The linearization target is least-squares nearest point, or zero movement."""
    residual = obs-rec if mode!='derivative' else torch.zeros_like(obs)
    lhs,rhs = equations(a,t,residual)
    if mode!='value':
        # For each span vector v, solve T dW Df[v] ~= v - T W Df[v].
        # The discarded component perpendicular to T is constant in this fit.
        factor = (.025*radius)**2/len(basis)
        for v,u in zip(basis,df):
            miss = v-(t@(u@w.T)[...,None]).squeeze(2)
            gram,cross = equations(u,t,miss)
            lhs += factor*gram
            rhs += factor*cross
    if noisy is not None:
        lhs += noisy
    return solution((lhs,rhs),ridge).reshape_as(w)


def noisy_features(net,x,ts,seed):
    """Start at the same switch as the sampler. No sampling or validation seeds."""
    rng = torch.Generator(device=x.device).manual_seed(seed)
    source = x.repeat(2,1)
    t = ts+(.99-ts)*torch.rand((len(source),1),dtype=x.dtype,device=x.device,generator=rng)
    eps = torch.randn(source.shape,dtype=x.dtype,device=x.device,generator=rng)
    h = net.autoencoder.encode(t*source+(1.-t)*eps,t)
    return h,net.moe.gate(h).softmax(1)


def noisy_observations(probes,k,head):
    h,gate = probes
    weight = gate[:,k]
    v = head(h)
    a = torch.cat([v,torch.ones_like(v[:,:1])],1)
    return a,weight/weight.sum().clamp_min(1.e-16)


@torch.no_grad()
def fit(net,x,ridge,preserve=None):
    radius = (x-x.mean(0)).square().sum(1).mean().sqrt()
    _,s,vt = torch.linalg.svd(x-x.mean(0),full_matrices=False)
    basis = vt[s>1.e-5*s[0]]
    h = encode(net,x)
    score = net.moe.gate(h)
    mask = score.amax(1,keepdim=True)-score<.5
    models = {key:copy.deepcopy(net) for key in ('value','derivative','joint')}
    if preserve is not None:
        fit_noise = noisy_features(net,x,preserve,17)
        check_noise = noisy_features(net,x,preserve,31)
    log = []
    for k,expert in enumerate(net.moe.experts):
        obs = x[mask[:,k]]
        dist = distances(obs)
        dist[dist<=1.e-12] = torch.inf
        head = expert.encoder[:-1]
        def features(q):
            v = head(encode(net,q))
            return torch.cat([v,torch.ones_like(v[:,:1])],1)
        def decode(z):
            return net.autoencoder.decode(expert.decoder(z))
        a = features(obs)
        df = [torch.func.jvp(features,(obs,),(v.expand_as(obs),))[1] for v in basis]
        last = expert.encoder[-1]
        w = torch.cat([last.weight,last.bias[:,None]],1)
        z = a@w.T
        y = decode(z)
        t = _jacobians(decode,z)
        noisy = None
        if preserve is not None:
            q,weights = noisy_observations(fit_noise,k,head)
            jac = _jacobians(decode,q@w.T)
            noisy = equations(q,jac*(weights*len(q)).sqrt()[:,None,None],
                              torch.zeros_like(jac[:,:,0]))[0]
            v,p = noisy_observations(check_noise,k,head)
            reference = decode(v@w.T)
        err,rho = valid(obs,y,radius,dist)
        if not (err<=.05 and rho<1.):
            raise ValueError(f'Start chart {k} fails training checks.')
        for mode,model in models.items():
            delta = update(a,t,obs,y,basis,df,w,radius,mode,ridge,noisy)
            # Backtrack on this chart alone. Evaluate the actual nonlinear map,
            # after quantizing the fitted layer to production precision.
            for alpha in [2.**(-i) for i in range(11)]+[0.]:
                trial = (w+alpha*delta).float().double()
                prediction = decode(a@trial.T)
                error,ratio = valid(obs,prediction,radius,dist)
                drift = (prediction-y).square().sum(1).mean().sqrt()/radius
                noise_change = 0.
                if preserve is not None:
                    change = decode(v@trial.T)-reference
                    noise_change = float((p@change.square().sum(1)).sqrt()/radius)
                if error<=.05 and ratio<1. and drift<=.005 and noise_change<=.005:
                    break
            else:
                raise ValueError('Could not recover the original feasible model.')
            layer = model.moe.experts[k].encoder[-1]
            layer.weight.copy_(trial[:,:-1])
            layer.bias.copy_(trial[:,-1])
            log.append(dict(expert=k,mode=mode,n=len(obs),span=len(basis),alpha=alpha,
                            noise_change=noise_change if preserve is not None else None,
                            drift=float(drift),initial_error=err,initial_rho=rho,
                            error=error,rho=ratio))
    return models,log


def run(cfg):
    folder = OUT/cfg.tag
    folder.mkdir(parents=True,exist_ok=False)
    net,state,x,_,ts,_ = inputs(cfg)
    models,log = fit(net.double().eval(),x.double(),cfg.ridge,ts if cfg.preserve else None)
    table(folder/'fit.csv',log)
    for key,m in models.items():
        (folder/key).mkdir()
        params = dict(start=cfg.start,mode=key,ridge=cfg.ridge,preserve=cfg.preserve)
        save_state(folder/key/f'{cfg.name}.pth',dict(state,model=m.float().state_dict(),
                                                     encoder_fit=params))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=['ks','lorenz'])
    p.add_argument('tag')
    p.add_argument('start')
    p.add_argument('--ridge',type=float,default=1.e-5)
    p.add_argument('--preserve',action='store_true',help='Also protect each noisy prediction.')
    p.add_argument('--device',default='cuda')
    p.add_argument('--source',type=Path,default=ROOT)
    torch.set_num_threads(1)
    run(p.parse_args())
