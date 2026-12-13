"""Evaluate the mathematical Softplus without a linear cutoff, at fixed weights."""
import argparse
import copy

import torch
from torch import nn

from pilot import OUT, load, prepare
from report import table


class SmoothPlus(nn.Softplus):
    """Use a single expression on both sides of the usual cutoff beta*x=20."""
    def __init__(self,beta):
        super().__init__(beta=beta,threshold=float('inf'))

    def forward(self,x):
        return torch.logaddexp(x*self.beta,x.new_zeros(()))/self.beta


def analytic(net):
    for name,child in net.named_children():
        if isinstance(child,nn.Softplus):
            setattr(net,name,SmoothPlus(child.beta))
        elif isinstance(child,nn.ReLU):
            raise ValueError('Expected a Softplus chart model')
        else:
            analytic(child)
    return net


@torch.no_grad()
def compare(model,points):
    net = analytic(copy.deepcopy(model))
    def outputs(m,p):
        h = m.autoencoder.encode(.99*p,p.new_full((len(p),1),.99))
        logits = m.moe.gate(h)
        values = [branch(h) for branch in m.moe.experts]
        f,z = [torch.stack(parts,1) for parts in zip(*values)]
        y = m.autoencoder.decode(f.flatten(0,1)).unflatten(0,logits.shape)
        return logits,z,y

    maxima = dict(logit_max=0.,coord_max=0.,decoded_max=0.)
    flips = 0
    for batch in points.split(256):
        a,b = outputs(model,batch),outputs(net,batch)
        flips += int((a[0].argmax(1)!=b[0].argmax(1)).sum())
        use = (a[0].amax(1,keepdim=True)-a[0]<.5)|(b[0].amax(1,keepdim=True)-b[0]<.5)
        for key,left,right in zip(maxima,a,b):
            delta = left-right
            if delta.ndim==3:
                delta = delta[use].norm(dim=1)
            if not torch.isfinite(delta).all():
                raise ArithmeticError('Nonfinite comparison')
            maxima[key] = max(maxima[key],float(delta.abs().max()))
    return dict(samples=len(points),owner_changes=flips,**maxima)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tags',nargs='+')
    args=p.parse_args()
    torch.set_num_threads(1)
    for tag in args.tags:
        folder=OUT/tag
        records = []
        for path in sorted(folder.glob('*.pth')):
            model=load(path.stem,tag).double().eval()
            pts=prepare(path.stem,model.data_seed)[1].double()
            records.append(dict(tag=tag,name=path.stem,**compare(model,pts)))
        table(folder/'analytic.csv',records)
