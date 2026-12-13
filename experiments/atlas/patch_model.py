"""A shared radial encoder and readout around the original 64-1-64 MoE."""
import torch
from torch import nn

from pilot import smooth
from core.model import MoE_AE
from patch_basis import Response,Readout


class Backbone(nn.Module):
    def __init__(self,early,enc,dec,q,axes,radius):
        super().__init__()
        self.early = early
        self.enc,self.dec = enc,dec
        self.register_buffer('q',q)
        self.register_buffer('axes',axes)
        self.radius = float(radius)

    def coordinates(self,x):
        return ((x.double()-self.q)@self.axes)/self.radius

    def decode(self,h):
        return (self.q+self.radius*(self.dec(h).double()@self.axes.T)).to(h)

    def encode(self,x,t):
        v = self.coordinates(x.double()/t.double())
        sigma = (1.-t.double())/(t.double()*self.radius)
        return self.enc(v,sigma).to(x)

    def forward(self,x,t):
        # The Phase 1 denoiser handles the high-noise part of sampling.
        return self.early(x,t)


class Model(nn.Module):
    def __init__(self,backbone,moe):
        super().__init__()
        self.autoencoder = backbone
        self.moe = moe

    def forward(self,x,t,hard=False):
        base = self.autoencoder
        h = base.encode(x,t)
        return self.moe(h,hard=hard,decode=base.decode)

    def state(self):
        # Phase 1 is a separate unmodified checkpoint.
        base = self.autoencoder
        state = {k:v.detach().cpu() for k,v in self.state_dict().items()
                 if not k.startswith('autoencoder.early.')}
        return dict(model=state,radius=base.radius,mode=base.enc.mode,step=base.enc.step)

    @classmethod
    def restore(cls,early,state):
        model = state['model']
        def args(prefix,keys):
            return [model['autoencoder.'+prefix+k] for k in keys.split()]
        enc = Response(args('enc.','c v acc off base slope'),state['step'],state['mode'])
        dec = Readout(*args('dec.','centers directions values slopes band'),
                      model.get('autoencoder.dec.second'))
        base = Backbone(early,enc,dec,*args('','q axes'),state['radius'])
        net = cls(base,smooth(MoE_AE(64,1,2),6.))
        missing,extra = net.load_state_dict(model,strict=False)
        if extra or any(not k.startswith('autoencoder.early.') for k in missing):
            raise ValueError('Incomplete patch model.')
        return net.eval()
