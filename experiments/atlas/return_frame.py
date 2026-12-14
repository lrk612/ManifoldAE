"""Correct the decoder's own coordinate return on top of a fixed observed-state encoder."""
import copy

import torch
from torch import nn

from direction_mesh import main
from spatial_mesh import prepare
from step_overlap import differential
from verify import encode


class InverseReturn(nn.Module):
    """Solve phi(psi(u))=z by one or two bounded residual iterations, starting at u=z."""
    def __init__(self,encoder,decoder,shared,radius,steps):
        super().__init__()
        self.encoder,self.decoder,self.shared = encoder,decoder,shared
        self.radius,self.steps = radius,steps

    def forward(self,z):
        u = z
        for _ in range(self.steps):
            y = self.shared.decode(self.decoder(u))
            code = self.encoder(self.shared.encode(.99*y,y.new_full((len(y),1),.99)))
            delta = u-code
            # Identity near observed codes, continuously differentiable for large displacements.
            r = (delta.square().sum(1,keepdim=True)+1.e-24).sqrt()/self.radius
            scale = torch.where(r<=1.,1.,(1.+(r-1.).tanh())/r)
            u = z+delta*scale
        return self.decoder(u)


@torch.no_grad()
def attach(net,x,steps):
    if steps not in (0,1,2):
        raise ValueError('Unexpected number of return iterations.')
    model = copy.deepcopy(net)
    h = encode(model,x)
    s = model.moe.gate(h)
    use = s.amax(1,keepdim=True)-s<.5
    records = []
    for k,e in enumerate(model.moe.experts):
        z = e.encoder(h[use[:,k]])
        def mapping(v):
            return e.encoder(encode(model,model.autoencoder.decode(e.decoder(v))))
        if not len(z):
            raise ValueError('Missing return samples.')
        radius = max(1.e-6,2*float((mapping(z)-z).norm(dim=1).max()))
        if steps:
            e.decoder = InverseReturn(e.encoder,e.decoder,model.autoencoder,radius,steps)
        y,J = differential(mapping,z)
        identity = torch.eye(z.size(1),device=z.device,dtype=z.dtype)
        stretch = torch.linalg.matrix_norm(J-identity,ord=2)
        records.append(dict(expert=k,n=len(z),radius=radius,
                            return_max=float((y-z).norm(dim=1).max()),
                            derivative_max=float(stretch.max()),noncontracting=int((stretch>=1).sum())))
    return model,records


def compare(net,x):
    models,_ = prepare(net,x)
    group,log = {},[]
    for parent in ('base','local'):
        for steps in (0,1,2):
            name = parent if not steps else f'{parent}_{steps}'
            group[name],scores = attach(models[parent],x,steps)
            log.extend(dict(tag=name,**r) for r in scores)
    return group,log


if __name__=='__main__':
    main(compare)
