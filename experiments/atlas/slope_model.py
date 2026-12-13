"""Control decoder deformation per unit of old decoded length."""
import copy

import numpy as np
from scipy.spatial.distance import pdist
import torch

from chart_step import decode_frame
from chord_project import restore
from lift_model import Lifted,design,knots,residuals,samples
from verify import encode


def derivative(z,decoder,T,c,width):
    """Jacobian of the design in a frame orthonormal for the decoder metric."""
    f,F = decode_frame(decoder,(),z)
    a = design(f,c,width)
    # D log k, including the derivative of the common normalization.
    v = F.double()
    g = (c.double()@v-(f.double()[:,:,None]*v).sum(1,keepdim=True))/width.double()[None,:,None].square()
    J = a[:,:,None]*(g-(a[:,:,None]*g).sum(1,keepdim=True))
    s,Q = torch.linalg.eigh(T.mT@T)
    valid = s>1.e-14*s[:,-1:]
    inv = torch.where(valid,s.rsqrt(),0.)
    return (J@Q)*inv[:,None,:]


@torch.no_grad()
def protect(net,x,metric):
    """Project both point and chord constraints with the old output subtracted."""
    model = copy.deepcopy(net).double().cpu()
    pts = x.cpu().double()
    radius = float((pts-pts.mean(0)).square().sum(1).mean().sqrt())
    h = encode(model,pts)
    s = model.moe.gate(h)
    use = s.amax(1,keepdim=True)-s<.5
    shared = model.autoencoder
    blocks = []
    for k,e in enumerate(model.moe.experts):
        f = e(h[use[:,k]])[0]
        obs = pts[use[:,k]]
        r = obs-shared.base.decode(f)
        A = design(f,shared.centers,shared.width)
        i,j = np.triu_indices(len(obs),1)
        blocks.append((A.numpy(),r.numpy(),i,j,pdist(obs.numpy())))
    w = shared.W.numpy().copy()
    info = restore(blocks,np.linalg.inv(metric.cpu().numpy()),w,radius)
    # The starting chart has already passed the original finite training audit.
    if info['remaining']:
        w.fill(0.)
    net.autoencoder.W.copy_(torch.from_numpy(w))
    return info


@torch.no_grad()
def fit(net,x,strict=True,count=384,ridge=.01):
    blocks = list(samples(net,x))
    f = torch.cat([b[-1] for b in blocks])
    c,width = knots(f,count)
    A = design(f,c,width)
    radius = (x-x.mean(0)).square().sum(1).mean().sqrt()
    base = A.T@A
    base.diagonal().add_(ridge*base.diagonal().mean())
    change = torch.zeros_like(base)
    rhs = A.new_zeros((len(c),x.size(1)))
    for (i,r,T),(decoder,ids,z,_) in zip(residuals(net.autoencoder,x,blocks),blocks):
        B = derivative(z,decoder,T,c,width).transpose(1,2).flatten(0,1)
        change.addmm_(B.T,B)
        rhs.addmm_(A[i].T,r)
    models,logs = dict(base=net),[]
    for tag,weight in [('bounded' if strict else 'full',0.),('smooth',.05)]:
        gram = base+(weight*radius)**2*change
        W = torch.linalg.solve(gram,rhs)
        model = copy.deepcopy(net)
        model.autoencoder = Lifted(model.autoencoder,c,width,W.to(f)).eval()
        stats = protect(model,x,gram) if strict else {}
        w = model.autoencoder.W.double()
        rms = float((((change@w)*w).sum()/len(f)).clamp_min(0).sqrt())
        logs.append(dict(tag=tag,sites=len(f),centers=len(c),ridge=ridge,weight=weight,
                         rms_deformation=rms,**stats))
        models[tag] = model
    return models,logs


def build(net,x):
    from chart_step import variants
    models,_ = variants(net,x)
    return fit(models['safe'],x)


if __name__=='__main__':
    import step_eval
    import step_probe
    cfg = step_eval.arguments()
    step_eval.run(cfg,build)
    if not cfg.sample:
        step_probe.run(cfg,build)
