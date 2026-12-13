"""Reuse the directional design across decoders with identical domains and codes."""
import argparse
from pathlib import Path

import torch

from pilot import OUT,ROOT
from connected_fit import inputs
from readout_eval import candidates,splits
from readout_linear import linearize,maps
from report import table
from soft_tangent import tangent_terms
from tangent_validation import directions


def extremes(x):
    """Singular values of [batch,d,D] for one direction or an orthonormal plane."""
    if x.size(1)==1:
        length = x[:,0].norm(dim=1)
        return length,length
    if x.size(1)!=2:
        raise ValueError('Expected a vector or a plane.')
    a,b = x.unbind(1)
    aa,bb,ab = a.square().sum(1),b.square().sum(1),(a*b).sum(1)
    gap = torch.hypot(aa-bb,2*ab)
    maximum = ((aa+bb+gap)/2).sqrt()
    minimum = ((aa+bb-gap)/2).clamp_min(0).sqrt()
    return minimum,maximum


@torch.no_grad()
def measure(models,x,b):
    if not len(x):
        raise ValueError('No resolvable tangent directions.')
    ref = models['base']
    weights = {}
    for tag,net in models.items():
        last = net.double().eval().requires_grad_(False).autoencoder.decoder[-1]
        weights[tag] = torch.cat((last.weight.T,last.bias[None]))
    results = {tag:[] for tag in weights}
    checks = {}
    for n,(u,v) in enumerate(zip(x.split(512),b.split(512))):
        logits = maps(ref,u)[1]
        overlap = (logits.amax(1,keepdim=True)-logits<.5).sum(1)>1
        pairs = [linearize(ref,u,d)[1:] for d in v.unbind(2)]
        fixed,full = (torch.stack(q,1) for q in zip(*pairs))
        for tag,w in weights.items():
            z = full@w
            true = v.transpose(1,2)
            lo,hi = extremes(z)
            soft = extremes(z-true)[1]
            frozen = extremes(fixed@w-true)[1]
            route = extremes((full-fixed)@w)[1]
            if not n:
                expected = tangent_terms(models[tag],u[:32],v[:32])
                diff = max(float((r[:32]-s).abs().max()) for r,s in
                           zip((soft,route,frozen),expected[:3]))
                if diff>1.e-8:
                    raise ArithmeticError(f'Cached derivative mismatch for {tag}.')
                checks[tag] = diff
            results[tag].append(torch.stack((soft,frozen,route,lo,hi,overlap.double()),1))
    for tag,blocks in results.items():
        data = torch.cat(blocks)
        if not torch.isfinite(data).all():
            raise ArithmeticError('Nonfinite tangent diagnostics.')
        soft,frozen,route,lo,hi,overlap = data.unbind(1)
        yield dict(tag=tag,n=len(x),overlap=int(overlap.sum()),jvp_check=checks[tag],
                   soft_bad=int((soft>=1).sum()),branch_bad=int((frozen>=1).sum()),
                   added=int(((soft>=1)&(frozen<1)).sum()),removed=int(((soft<1)&(frozen>=1)).sum()),
                   overlap_bad=int(((soft>=1)&overlap.bool()).sum()),soft_max=float(soft.max()),
                   soft_p95=float(soft.quantile(.95)),routing_max=float(route.max()),
                   branch_max=float(frozen.max()),sigma_min=float(lo.min()),sigma_max=float(hi.max()),
                   near_zero=int((lo<1.e-6).sum()))


@torch.no_grad()
def run(cfg):
    dest = OUT/(cfg.dest or cfg.tag)/'probe.csv'
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    net,_,_,_,_,ds = inputs(cfg)
    models = candidates(cfg,net)
    rows = []
    for split,tracks in splits(cfg,ds):
        # CPU eigensolver for the many 64x64 neighborhood covariance matrices.
        for basis,x,b in directions(tracks.cpu()):
            data = list(measure(models,x.to(cfg.device),b.to(cfg.device)))
            rows.extend(dict(name=cfg.name,K=net.moe.n_experts,split=split,basis=basis,
                        excluded=tracks.size(0)*tracks.size(1)-len(x),**r) for r in data)
            print(split,basis,[(r['tag'],r['soft_bad']) for r in data],flush=True)
    table(dest,rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('ks','lorenz'))
    p.add_argument('tag')
    p.add_argument('start')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--modes',nargs='+',default=['value','branch','frozen','full','robust'])
    p.add_argument('--seeds',type=int,nargs='+',default=[20261219,20261220])
    p.add_argument('--dest')
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args())
