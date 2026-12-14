"""Use the noisy state only to refine local coordinates with one bounded inverse step."""
import copy
import torch
from torch import nn

from chart_step import decode_frame,step,select
from pilot import neighbors
import step_eval
import step_probe


class Features(nn.Module):
    """Make the observed diffusion input available to the encoders, never to the inverse."""
    def __init__(self,base):
        super().__init__()
        self.base = base

    def encode(self,x,t):
        t = t.clamp_min(.01)
        return torch.cat((self.base.encode(x,t),x/t,t),1)

    def decode(self,h):
        return self.base.decode(h)

    def forward(self,x,t):
        return self.base(x,t)


class Gate(nn.Module):
    def __init__(self,gate,D):
        super().__init__()
        self.gate,self.D = gate,D

    def forward(self,h):
        return self.gate(h[:,:-self.D-1].contiguous())


class Coordinate(nn.Module):
    def __init__(self,expert,decoder,D,radius,variance):
        super().__init__()
        self.initial,self.branch,self.shared = expert.encoder,expert.decoder,decoder
        self.D,self.strength = D,1.
        self.register_buffer('radius',radius)
        self.register_buffer('variance',variance)

    def proposal(self,h,t=None):
        z = self.initial(h[:,:-self.D-1].contiguous())
        x = h[:,-self.D-1:-1]
        y,B = decode_frame(self.branch,self.shared,z)
        return z,step(B,x-y,self.radius)

    def forward(self,h,t=None):
        if self.strength==0.:
            return self.initial(h[:,:-self.D-1].contiguous())
        z,dz = self.proposal(h)
        t = h[:,-1:]
        ratio = ((1.-t)/t).square()
        # Full strength at the fixed evaluation time. Attenuate x_t/t at higher noise.
        weight = (self.variance+(.01/.99)**2)/(self.variance+ratio).clamp_min(1.e-12)
        return z+self.strength*weight.clamp_max(1.)*dz


@torch.no_grad()
def update(net,x,variance):
    full = copy.deepcopy(net).eval().requires_grad_(False)
    base = full.autoencoder
    shared = getattr(base,'backbone',base)
    decoder = shared.decoder
    if hasattr(shared,'from_bottleneck'):
        decoder = nn.Sequential(shared.from_bottleneck,nn.Unflatten(1,shared.deep_shape),*decoder)
    radius = (x-x.mean(0)).norm()/len(x)**.5
    if not 0.<float(variance)<float('inf'):
        raise ValueError('Unresolved neighborhood scale.')
    full.autoencoder = Features(base)
    full.moe.gate = Gate(full.moe.gate,x.size(1))
    for expert in full.moe.experts:
        expert.encoder = Coordinate(expert,decoder,x.size(1),radius,variance)
    return full.eval()


@torch.no_grad()
def variants(net,x):
    if len(x)<2:
        raise ValueError('Need training neighbors.')
    d = net.moe.experts[0].decoder[0].in_features
    ids = neighbors(x,min(len(x)-1,32))[:,-1]
    var = (x-x[ids]).square().sum(1).median()/d
    full = update(net,x,var)
    records = select(full,x)
    safe = copy.deepcopy(full)
    for expert,record in zip(safe.moe.experts,records):
        expert.encoder.strength = record['alpha']
        record.update(variance=float(var),radius=float(expert.encoder.radius))
    return dict(base=net,raw_step=full,raw_safe=safe),records


if __name__=='__main__':
    cfg = step_eval.arguments()
    step_eval.run(cfg,variants)
    if not cfg.sample:
        step_probe.run(cfg,variants)
