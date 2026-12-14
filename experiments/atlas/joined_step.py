"""Combine a pointwise tangent projection with a chart-wide trained correction."""
import copy

from torch import nn

from chart_step import decode_frame,step
from junction_eval import run
from scale_eval import options
from transport_run import restore


class Joined(nn.Module):
    def __init__(self,source,layer,factor):
        super().__init__()
        self.source,self.layer,self.factor = source,layer,factor

    def forward(self,h):
        # Both proposals start at the same unmodified coordinate.
        c = self.source
        z = c(h)
        x,t = h[:,-c.D-1:-1],h[:,-1:]
        y,B = decode_frame(c.branch,c.shared,z)
        u = step(B,x-y,c.radius)
        if self.factor:
            u = u+self.factor*self.layer(x)
        ratio = ((1.-t)/t).square()
        alpha = (c.variance+(.01/.99)**2)/(c.variance+ratio).clamp_min(1.e-12)
        return z+alpha.clamp_max(1.)*u


def combined(models):
    base = models['base']
    result = {'base':base}
    for tag,key,factor in [('second','guard',0.),('half','guard',.5),
                           ('sum','guard',1.),('limited','retain',1.)]:
        net = copy.deepcopy(base)
        for e,branch in zip(net.moe.experts,models[key].moe.experts):
            e.encoder = Joined(e.encoder,branch.encoder.layer,factor)
        result[tag] = net
    return result


def build(cfg,base,x):
    return combined(restore(cfg,base,x))


if __name__=='__main__':
    run(options(spatial=True),build)
