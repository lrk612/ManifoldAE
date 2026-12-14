"""Damp the encoder's inverse step using decoder curvature on its training support."""
import copy
import math

import torch
from torch import nn

from chart_step import decode_frame,step as solve
from matched_projection import wrap
from verify import encode


GAMMA = 1.35
LIGHT = GAMMA/10


def length(r,radius):
    # Keep the adaptive ridge differentiable even at a zero residual.
    return (r.square().sum(1)+(1.e-8*radius)**2).sqrt()


class Damped(nn.Module):
    """Corrections stay inside the encoder. The decoder still takes just one code."""
    def __init__(self,coordinate,records,mode):
        super().__init__()
        self.coordinate = coordinate
        self.fixed = mode=='fixed'
        gamma = LIGHT if mode=='light' else GAMMA
        count = 2 if mode=='damped' else 1
        self.register_buffer('slope',coordinate.radius.new_tensor(
            [gamma*r['curvature'] for r in records[:count]]))
        self.register_buffer('median',coordinate.radius.new_tensor(records[0]['residual']))

    def forward(self,h,t=None):
        c = self.coordinate
        z = c.initial(h[:,:-c.D-1].contiguous())
        x,t = h[:,-c.D-1:-1],h[:,-1:]
        weight = (c.variance+(.01/.99)**2)/(c.variance+((1.-t)/t).square()).clamp_min(1.e-12)
        for i,slope in enumerate(self.slope):
            # As in matched_projection, the second pass uses the full time weight.
            strength = c.strength if i==0 else 1.
            if strength==0.:
                continue
            y,B = decode_frame(c.branch,c.shared,z)
            r = x-y
            norm = self.median if self.fixed else length(r,c.radius)
            z = z+strength*weight.clamp_max(1.)*solve(B,r,c.radius,slope*norm)
        return z


def profile(c,h,previous):
    """L is the training 95th percentile of ||D B||_F, not a global bound."""
    values = []
    for v in h.split(512) if len(h) else ():
        z = previous(v) if previous is not None else c.initial(v[:,:-c.D-1].contiguous())
        def frame(code):
            return decode_frame(c.branch,c.shared,code)
        square = z.new_zeros(len(z))
        for e in torch.eye(z.size(1),dtype=z.dtype,device=z.device):
            (y,B),(_,dB) = torch.func.jvp(frame,(z,),(e.expand_as(z),))
            square += dB.square().sum((1,2))
        residual = length(v[:,-c.D-1:-1]-y,c.radius)
        trace = B.square().sum((1,2))/z.size(1)
        values.append(torch.stack((square.sqrt(),residual,trace),1))
    # An empty training chart does not acquire a fitted correction.
    metrics = torch.cat(values) if values else h.new_zeros(1,3)
    if not torch.isfinite(metrics).all():
        raise ArithmeticError('Nonfinite curvature statistics.')
    curvature,residual,trace = metrics.unbind(1)
    L = float(curvature.quantile(.95))
    med = float(residual.median())
    ratio = float((L*residual/(trace+1.e-12)).median())
    if not math.isfinite(ratio):
        raise ArithmeticError('Nonfinite relative damping.')
    return dict(n=len(h),curvature=L,residual=med,trace=float(trace.median()),
                gamma=GAMMA,light_gamma=LIGHT,fixed_ridge=GAMMA*L*med,
                adaptive_ratio=GAMMA*ratio,light_ratio=LIGHT*ratio)


@torch.no_grad()
def compare(ref,points):
    """Fit both steps in float64. Step two is calibrated at the actual adaptive codes."""
    if points.ndim!=2 or not len(points):
        raise ValueError('Expected a nonempty training matrix.')
    train = copy.deepcopy(ref).double().eval().requires_grad_(False)
    h = torch.cat([encode(train,v.double()) for v in points.split(512)])
    logits = train.moe.gate(h)
    support = logits.amax(1,keepdim=True)-logits<.5
    records = []
    for k,e in enumerate(train.moe.experts):
        c = e.encoder
        hk = h[support[:,k]]
        first = dict(expert=k,stage=1,strength=c.strength,**profile(c,hk,None))
        updated = Damped(c,[first],'adaptive')
        later = dict(expert=k,stage=2,strength=1.,**profile(c,hk,updated))
        records.extend((first,later))
    models = dict(base=ref,fixed=None,adaptive=None,second=wrap(ref),damped=None,light=None)
    for tag,model in models.items():
        if model is not None:
            continue
        model = copy.deepcopy(ref)
        for k,e in enumerate(model.moe.experts):
            e.encoder = Damped(e.encoder,records[2*k:2*k+2],tag)
        models[tag] = model.eval().requires_grad_(False)
    return models,records
