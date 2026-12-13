"""Replace the large shared dictionaries without changing the scalar experts."""
import torch
from torch import nn

from pilot import smooth
from core.model import MoE_AE
from patch_model import Backbone,Model
from poly_encoder import restore_encoder


def dense(d):
    return nn.Sequential(nn.Linear(d,192),nn.SiLU(),nn.Linear(192,192),nn.SiLU(),
                         nn.Linear(192,192),nn.SiLU(),nn.Linear(192,64))


class DenseEncoder(nn.Module):
    def __init__(self,basis,variance):
        super().__init__()
        self.register_buffer('basis',basis)
        self.register_buffer('variance',variance)
        self.net = dense(65)

    def forward(self,x,sigma):
        # Whiten only reliable directions, using training statistics.
        s = sigma.to(self.basis)
        a = (x.to(self.basis)@self.basis)/(self.variance+s.square()).sqrt()
        return self.net(torch.cat((a,torch.log1p(100*s)),1)).to(x)


class DenseDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = dense(64)

    def forward(self,f):
        return self.net(f.to(self.net[0].weight)).to(f)


def features(f,omega):
    a = f@omega
    return torch.cat((a.sin(),a.cos(),f,torch.ones_like(f[:,:1])),1)


class FourierDecoder(nn.Module):
    def __init__(self,omega,readout):
        super().__init__()
        self.register_buffer('omega',omega)
        self.register_buffer('readout',readout)

    def forward(self,f):
        return (features(f.to(self.omega),self.omega)@self.readout).to(f)


def fit_fourier(f,x,z,k,seed,width=384):
    """Use alternating samples in each expert's coordinate order for bandwidth selection."""
    order = torch.argsort(z.flatten())
    order = torch.cat([order[k[order]==j] for j in k.unique(sorted=True)])
    a,y = f[order].double().cpu(),x[order].double().cpu()
    unit = torch.randn(a.shape[1],width,dtype=a.dtype,
                       generator=torch.Generator().manual_seed(seed))/a.shape[1]**.5
    def solve(b,c):
        gram = b.T@b
        gram.diagonal().add_(1.e-7)
        return torch.linalg.solve(gram,b.T@c)
    records = []
    for scale in (4,8,16,32,48):
        design = features(a,scale*unit)
        w = solve(design[::2],y[::2])
        error = (design[1::2]@w-y[1::2]).square().sum(1).mean().sqrt()
        records.append(dict(freq=scale,validation=float(error),norm=float(w.norm())))
    # Prefer lower frequencies if the held-out RMS is within 2% of the minimum.
    limit = 1.02*min(r['validation'] for r in records)
    choice = next(r for r in records if r['validation']<=limit)
    omega = choice['freq']*unit
    readout = solve(features(a,omega),y)
    for r in records:
        r['chosen'] = int(r is choice)
    return FourierDecoder(omega,readout).to(f.device),records


def compact(early,state,encoder='poly',decoder='fourier',teacher=None):
    """The two single-component controls alone require a reference module."""
    e = state.get(encoder)
    if encoder=='poly':
        enc = restore_encoder(e)
    elif encoder=='mlp_e':
        enc = DenseEncoder(e['basis'],e['variance'])
        enc.load_state_dict(e)
    elif encoder=='ref' and teacher is not None:
        enc = teacher.autoencoder.enc
    else:
        raise ValueError('Unknown encoder or missing reference.')
    d = state.get(decoder)
    if decoder=='fourier':
        dec = FourierDecoder(d['omega'],d['readout'])
    elif decoder=='mlp_d':
        dec = DenseDecoder()
        dec.load_state_dict(d)
    elif decoder=='ref' and teacher is not None:
        dec = teacher.autoencoder.dec
    else:
        raise ValueError('Unknown decoder or missing reference.')
    base = Backbone(early,enc,dec,state['q'].double(),state['axes'].double(),state['radius'])
    moe = smooth(MoE_AE(64,1,2),6.)
    moe.load_state_dict(state['moe'])
    return Model(base,moe).eval().requires_grad_(False)
