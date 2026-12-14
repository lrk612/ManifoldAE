"""Paired bounded readout at the original branch features, with no changes to codes."""
import torch
from torch import nn

from lift_model import design,knots
from pair_eval import run
from pair_model import arguments,restore
from verify import encode


class Kernel(nn.Module):
    def __init__(self,f,x,count=768):
        super().__init__()
        c,width = knots(f,count)
        a = design(f,c,width)
        gram = a.T@a
        gram.diagonal().add_(.001*gram.diagonal().mean())
        w = torch.linalg.solve(gram,a.T@x.double())
        self.register_buffer('centers',c)
        self.register_buffer('width',width)
        self.register_buffer('W',w)

    def forward(self,f):
        return (design(f,self.centers,self.width)@self.W).to(f)


@torch.no_grad()
def readout(net,p):
    # Use the same observed targets as the Fourier fit.
    x = p.raw[p.order]
    h = torch.cat([encode(net,b) for b in x.split(64)])
    s = net.moe.gate(h)
    mask = s.amax(1,keepdim=True)-s<6.
    f = net.moe.expert_outputs(h)[0]
    base = net.autoencoder
    a = ((x-base.mean)@base.axes)/base.radius
    base.dec = Kernel(f[mask],a[:,None].expand_as(f)[mask]).eval()
    return net


def bounded(p,cfg,mode,folder):
    return readout(restore(p,cfg,mode,folder),p)


if __name__=='__main__':
    run(arguments(),bounded,'bounded')
