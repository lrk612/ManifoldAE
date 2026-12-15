"""Frozen tangent frames and first-order inverse objectives at training observations."""
import torch
from torch import nn
from torch.nn.functional import linear

from basin_scan import checkpoint
from core.model import BottleneckNet
from domain_frame import frames
from pilot import smooth
from verify import encode
from origin_fit import digest


ARMS = ('firm','jet','identity','teacher')


def propagate(layers,value,tangent):
    """Jointly propagate values and d independent directions through a smooth MLP."""
    for layer in layers:
        if isinstance(layer,nn.Linear):
            value = layer(value)
            tangent = linear(tangent,layer.weight)
        elif isinstance(layer,nn.Softplus):
            v = layer.beta*value
            slope = torch.where(v>layer.threshold,torch.ones_like(value),v.sigmoid())
            tangent = slope[:,None]*tangent
            value = layer(value)
        else:
            raise ValueError(type(layer))
    return value,tangent


@torch.no_grad()
def directions(args,net,x,arm):
    d = net.moe.experts[0].encoder[-1].out_features
    b = torch.from_numpy(frames(x.cpu().numpy(),d)).to(x)
    def features(v):
        return encode(net,v)
    def differential(fn):
        return torch.stack([torch.func.jvp(fn,(x,),(q,))[1] for q in b.unbind(1)],1)
    dh = differential(features)
    target = None
    if arm=='identity':
        target = b
    if arm=='teacher':
        ck = checkpoint(*args[:4])
        if ck['meta']['observations']!=digest(x.float()):
            raise ValueError('Mismatched Phase 1 training data')
        teacher = smooth(BottleneckNet(64),18.)
        teacher.load_state_dict(ck['model'])
        teacher.double().eval().requires_grad_(False)
        target = differential(lambda v:teacher(.99*v,v.new_full((len(v),1),.99)))
    return dh,target


@torch.no_grad()
def term(values,indices,original,net,h,z,k):
    dh,target = values
    dh = dh[indices]
    enc = net.moe.experts[k].encoder
    expert = original.moe.experts[k]
    _,dz = propagate(enc,h,dh)
    if target is None:
        # Both chart heads consume the same frozen Phase 1 features.
        _,goal = propagate([*expert.encoder,*expert.decoder,*original.autoencoder.decoder],h,dh)
    else:
        goal = target[indices]
    decoder = [*net.moe.experts[k].decoder,*net.autoencoder.decoder]
    def loss():
        y,j = propagate(decoder,z,dz)
        return y,(j-goal).square().sum(-1).mean()
    return loss
