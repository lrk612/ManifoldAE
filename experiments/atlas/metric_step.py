"""Temper a chart update when residual curvature competes with the local metric."""
import copy

import torch
from torch import nn

from chart_step import step
from matched_projection import wrap


def jet(expert,decoder,z):
    """Carry d first and d² second derivatives through the frozen MLP."""
    d = z.size(1)
    y = z
    B = torch.eye(d,device=z.device,dtype=z.dtype).expand(len(z),-1,-1)
    H = z.new_zeros(len(z),d,d*d)
    for layer in (*expert,*decoder):
        if isinstance(layer,nn.Linear):
            A = torch.nn.functional.linear(torch.cat((B,H),2).mT,layer.weight).mT
            B,H = A.split((d,d*d),2)
        elif isinstance(layer,nn.Softplus):
            a = layer.beta*y
            p = torch.where(a>layer.threshold,torch.ones_like(a),a.sigmoid())[:,:,None]
            H = p*H+layer.beta*p*(1.-p)*(B[:,:,:,None]*B[:,:,None,:]).flatten(2)
            B = p*B
        elif isinstance(layer,nn.ReLU):
            B,H = (y>0)[:,:,None]*B,(y>0)[:,:,None]*H
        else:
            raise TypeError(f'Expected an MLP, got {layer}.')
        y = layer(y)
    return y,B,H.unflatten(-1,(d,d))


def temper(B,H,r,mode):
    """Return the factor on the Gauss-Newton metric. Differentiable at zero."""
    gram = B.mT@B
    d = B.size(-1)
    ridge = .01*gram.diagonal(dim1=1,dim2=2).mean(1)+1.e-12
    if d==1:
        inv = (gram+ridge[:,None,None]).reciprocal()
    elif d==2:
        a,b,c = gram[:,0,0]+ridge,gram[:,0,1],gram[:,1,1]+ridge
        inv = torch.stack((c,-b,-b,a),1).view(-1,2,2)/(a*c-b*b)[:,None,None]
    else:
        inv = torch.linalg.inv(gram+torch.diag_embed(ridge[:,None].expand(-1,d)))
    if mode=='contract':
        # Exact signed residual correction to the least-squares Hessian.
        H = (r[:,:,None,None]*H).sum(1,keepdim=True)
    elif mode!='envelope':
        raise ValueError('Unrecognized curvature estimate.')
    # tr((M^-1 H)^2) = ||M^(-1/2) H M^(-1/2)||_F^2 for symmetric H.
    A = inv[:,None]@H
    energy = (A*A.mT).sum((1,2,3))
    if mode=='envelope':
        energy = energy*r.square().sum(1)
    return (1.+energy.clamp_min(0.)).sqrt()


class MetricStep(nn.Module):
    def __init__(self,coordinate,mode,n):
        super().__init__()
        self.coordinate,self.mode,self.n = coordinate,mode,n

    def forward(self,h,t=None):
        c = self.coordinate
        z = c.initial(h[:,:-c.D-1].contiguous())
        x,t = h[:,-c.D-1:-1],h[:,-1:]
        weight = (c.variance+(.01/.99)**2)/(c.variance+((1.-t)/t).square()).clamp_min(1.e-12)
        for i in range(self.n):
            strength = c.strength if not i else 1.
            if not strength:
                continue
            y,B,H = jet(c.branch,c.shared,z)
            r = x-y
            factor = temper(B,H,r,self.mode)
            # Divide the right-hand side before applying the original step cap.
            z = z+strength*weight.clamp_max(1.)*step(B,r/factor[:,None],c.radius)
        return z


def variants(ref):
    models = dict(base=ref,second=wrap(ref))
    for mode in ('contract','envelope'):
        for n in (1,2):
            net = copy.deepcopy(ref)
            for e in net.moe.experts:
                e.encoder = MetricStep(e.encoder,mode,n)
            models[mode+str(n)] = net
    return models
