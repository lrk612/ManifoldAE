"""Control the direction of a shared decoder update at fixed d-dimensional codes."""
import copy

import torch
from torch import nn

from chart_step import decode_frame
from verify import encode


def normal_part(T,r):
    """Project off the image of the OLD decoder derivative at the updated code."""
    if T.size(-1)==1:
        u = T.squeeze(-1)
        v = nn.functional.normalize(u,dim=1,eps=torch.finfo(T.dtype).tiny)
        return r-v*(v*r).sum(1,keepdim=True)
    return r-(T@(torch.linalg.pinv(T,rtol=1.e-7)@r.unsqueeze(-1))).squeeze(-1)


def design(f,centers,width):
    # Avoid cdist in the inference path. Use doubles for close pairs and JVPs.
    x,c = f.double(),centers.double()
    d2 = x.square().sum(1,keepdim=True)+c.square().sum(1)-2*(x@c.T)
    w = (-.5*d2/width.double().square()).exp()
    return w/(.05+w.sum(1,keepdim=True))


def knots(f,count):
    """Maximin centers and local bandwidths, shared by both regressions."""
    x = f.double()
    dist = (x-x.mean(0)).square().sum(1)
    centers = []
    for _ in range(min(count,len(x))):
        y = x.index_select(0,dist.argmax().view(1))
        centers.append(y)
        fresh = (x-y).square().sum(1)
        dist = fresh if len(centers)==1 else torch.minimum(dist,fresh)
    c = torch.unique(torch.cat(centers),dim=0)
    if len(c)<2:
        raise ValueError('Need distinct branch features.')
    d = torch.cdist(c,c,compute_mode='donot_use_mm_for_euclid_dist')
    width = .5*d.kthvalue(min(5,len(c)),dim=1).values
    return c.to(f),width.to(f)


class Lifted(nn.Module):
    """Keep the global diffusion path. Only the per-expert final decode changes."""
    def __init__(self,base,c,width,W):
        super().__init__()
        self.base = base
        self.register_buffer('centers',c)
        self.register_buffer('width',width)
        self.register_buffer('W',W)

    def encode(self,x,t):
        return self.base.encode(x,t)

    def decode(self,f):
        return self.base.decode(f)+design(f,self.centers,self.width).to(f)@self.W

    def forward(self,x,t):
        return self.base(x,t)


def samples(net,x):
    """Keep each (training observation, candidate chart) once."""
    h = torch.cat([encode(net,u) for u in x.split(64)])
    scores = net.moe.gate(h)
    use = scores.amax(1,keepdim=True)-scores<.5
    for k,e in enumerate(net.moe.experts):
        ids = torch.where(use[:,k])[0]
        for i in ids.split(64):
            if len(i):
                f,z = e(h[i])
                yield e.decoder,i,z,f


def residuals(base,x,blocks):
    shared = getattr(base,'backbone',base)
    layers = shared.decoder
    if hasattr(shared,'from_bottleneck'):
        layers = (shared.from_bottleneck,nn.Unflatten(1,shared.deep_shape),*layers)
    start = 0
    for decoder,ids,z,f in blocks:
        y,T = decode_frame(decoder,layers,z)
        torch.testing.assert_close(y,base.decode(f),atol=2.e-5,rtol=2.e-5)
        yield slice(start,start+len(z)),(x[ids]-y).double(),T.double()
        start += len(z)


@torch.no_grad()
def fit(net,x,count=384,ridge=.01):
    """Only training data. Equal designs, regularizers and output parameter counts."""
    blocks = list(samples(net,x))
    f = torch.cat([a[-1] for a in blocks])
    c,width = knots(f,count)
    A = design(f,c,width)
    gram = A.T@A
    gram.diagonal().add_(ridge*gram.diagonal().mean())
    # Solve on the short side, then stream the high-dimensional targets.
    P = torch.linalg.solve(gram,A.T)
    W = {tag:A.new_zeros((len(c),x.size(1))) for tag in ('full','normal')}
    energy = A.new_zeros(2)
    for i,r,T in residuals(net.autoencoder,x,blocks):
        q = normal_part(T,r)
        energy += torch.stack([r.square().sum(),q.square().sum()])
        W['full'].addmm_(P[:,i],r)
        W['normal'].addmm_(P[:,i],q)
    models,rows = dict(base=net),[]
    for tag,w in W.items():
        model = copy.deepcopy(net)
        # InverseStep.base remains the old teacher, even for noisy inputs.
        model.autoencoder = Lifted(model.autoencoder,c,width,w.to(f)).eval()
        models[tag] = model
        sums = A.new_zeros(3)
        for i,r,T in residuals(net.autoencoder,x,blocks):
            b = (A[i].to(f)@model.autoencoder.W).double()
            t = b-normal_part(T,b)
            sums += torch.stack([b.square().sum(),t.square().sum(),(r-b).square().sum()])
        rows.append(dict(tag=tag,sites=len(f),centers=len(c),ridge=ridge,coefficients=w.numel(),
                         normal_energy=float(energy[1]/energy[0].clamp_min(1.e-30)),
                         tangent_energy=float(sums[1]/sums[0].clamp_min(1.e-30)),
                         train_ratio=float((sums[2]/energy[0].clamp_min(1.e-30)).sqrt())))
    return models,rows
