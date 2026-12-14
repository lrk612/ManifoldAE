"""Evaluate near-clean transport and gate ties without passing raw inputs to the inverse."""
import copy
import torch

from chart_boundary import probe
from chart_conditional import penalty,TAGS
from chart_tracks import training,variants
from connected_fit import inputs
from core.phase2 import sampling_prediction
from pilot import OUT
from readout_eval import splits
from report import table
from step_eval import arguments


def response(net,x,eps,ts):
    """Per-coordinate velocity MSE for antithetic Gaussian draws at t=.99."""
    t = x.new_full((len(x),1),.99)
    clean,w = sampling_prediction(net,t*x,t,ts)
    if w is None:
        raise ValueError('Expected an active MoE.')
    bias = (clean-x)/(1.-t)
    draws = []
    for u in (eps,-eps):
        a = t*x+(1.-t)*u
        pred,p = sampling_prediction(net,a,t,ts)
        features,g = net.moe.expert_outputs(net.autoencoder.encode(a,t))
        y = net.autoencoder.decode(features.flatten(0,1)).unflatten(0,g.shape)
        manual = (g[:,:,None]*y).sum(1)
        torch.testing.assert_close(g,p)
        torch.testing.assert_close(pred,manual)
        shift = (pred-clean)/(1.-t)
        error = (pred-a)/(1.-t)-(x-u)
        total = ((y-x[:,None])/(1.-t[:,None])).square().mean(2)
        spread = ((y-pred[:,None])/(1.-t[:,None])).square().mean(2)
        draws.append(torch.stack((bias.square().mean(1),shift.square().mean(1),
                                  2*(bias*shift).mean(1),error.square().mean(1),
                                  (p*spread).sum(1),(p*total).sum(1),
                                  (p.argmax(1)!=w.argmax(1)).to(x),
                                  (manual-pred).abs().amax(1)),1))
    return torch.cat(draws)


def candidates(cfg,net,x):
    data = training(cfg,x)
    models,_ = variants(net,x,data,tags=('edges',))
    added,_ = variants(net,x,data,penalty=penalty,tags=TAGS)
    models.update(added)
    return models


@torch.no_grad()
def run(cfg,builder=candidates):
    dest = OUT/cfg.tag
    if cfg.sample or any((dest/key).exists() for key in ('boundary.csv','noise.csv')):
        raise FileExistsError(dest)
    net,_,x,scale,ts,ds = inputs(cfg)
    models = builder(cfg,net,x)
    models = {k:copy.deepcopy(m).eval().double() for k,m in models.items()}
    boundary,noise = [],[]
    for index,(split,tracks) in enumerate(splits(cfg,ds)):
        boundary.extend(dict(name=cfg.name,split=split,**r) for r in probe(models,tracks.double(),scale))
        pts = tracks.flatten(0,1).double()
        seed = 20261227+index
        rng = torch.Generator(device=x.device).manual_seed(seed)
        eps = torch.randn(pts.shape,device=x.device,dtype=pts.dtype,generator=rng)
        for tag,model in models.items():
            parts = torch.cat([response(model,v,e,ts) for v,e in zip(pts.split(256),eps.split(256))])
            if not torch.isfinite(parts).all():
                raise ValueError('Nonfinite noise test.')
            torch.testing.assert_close(parts[:,0:3].sum(1),parts[:,3],rtol=1.e-8,atol=1.e-10)
            torch.testing.assert_close(parts[:,3]+parts[:,4],parts[:,5],rtol=1.e-8,atol=1.e-10)
            keys = ('bias','response','cross','soft_v','disagreement','weighted_v')
            stats = dict(zip(keys,parts[:,:6].mean(0).tolist()))
            noise.append(dict(name=cfg.name,split=split,tag=tag,n=len(pts),seed=seed,scale=scale,
                              flips=int(parts[:,6].sum()),explicit=float(parts[:,7].max()),**stats))
            print(split,tag,stats,flush=True)
    dest.mkdir(exist_ok=True,parents=True)
    table(dest/'boundary.csv',boundary)
    table(dest/'noise.csv',noise)


if __name__=='__main__':
    run(arguments())
