"""Isolate extrapolation of a shared fit from shrinking the whole displacement."""
import copy
import sys

import torch

import geometry_study
from shared_surface import fit,Surface,Shared
from verify import encode


@torch.no_grad()
def support(ref,x,args):
    """Only evaluate training support. No test observations enter the fits."""
    net = copy.deepcopy(ref).double().eval()
    basis = {k:v.to(x.device) for k,v in args.items()}
    c = basis['c']
    h = torch.cat([encode(net,u.double()) for u in x.split(512)])
    scores = net.moe.gate(h)
    use = scores.amax(1,keepdim=True)-scores<.5
    track = []
    for k,e in enumerate(net.moe.experts):
        for h0 in h[use[:,k]].split(512):
            if not len(h0):
                continue
            y = (net.autoencoder.decode(e(h0)[0])-basis['mean'])/basis['radius']
            d = torch.cdist(y,c,compute_mode='donot_use_mm_for_euclid_dist')
            logits = -.5*(d/basis['width']).square()
            w = logits.softmax(1)
            outside = (d>basis['cutoff'])
            ratio = (w*outside).sum(1)
            mass = (logits.exp()*(1.-(d/basis['cutoff']).square()).clamp_min(0.).pow(3)).sum(1)
            track.append(torch.stack([ratio,outside.all(1).double(),mass/(.25+mass)],1))
    ratio,empty,total = torch.cat(track).T
    return dict(sites=len(ratio),extrapolated=float(ratio.mean()),majority=int((ratio>.5).sum()),
                uncovered=int(empty.sum()),retained=float(total.mean()))


@torch.no_grad()
def compare(ref,x):
    d = ref.moe.experts[0].decoder[0].in_features
    args,stats = fit(x,d)
    models = dict(base=ref)
    for key in ('scaled','trimmed'):
        model = copy.deepcopy(ref)
        layer = Surface(args,True,key).to(next(model.parameters()))
        model.autoencoder = Shared(model.autoencoder,layer)
        models[key] = model.eval().requires_grad_(False)
    return models,[dict(**stats,**support(ref,x,args))]


if __name__=='__main__':
    geometry_study.main(compare,sys.argv.pop(1))
