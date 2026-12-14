"""Keep decoder outputs in the same intersection by moving only the intrinsic code."""
import copy

import torch
from torch import nn

from chart_step import decode_frame
from observed_step import Coordinate


def differential(layer,u,v):
    """Propagate the d decoder tangent columns through the smooth shared MLP."""
    for m in layer:
        if isinstance(m,nn.Linear):
            v = nn.functional.linear(v.transpose(1,2),m.weight).transpose(1,2)
        elif isinstance(m,nn.Softplus):
            a = m.beta*u
            v = v*torch.where(a>m.threshold,torch.ones_like(a),a.sigmoid())[:,:,None]
        elif isinstance(m,nn.ReLU):
            v = v*(u>0)[:,:,None]
        else:
            raise TypeError(type(m))
        u = m(u)
    return u,v


def scores(base,gate,y,B):
    """Score a reconstruction at the fixed clean time, independent of the input time."""
    # The noise.Corrected adapter and its spatial Jacobian vanish at t=.99.
    base = getattr(base,'backbone',base)
    t = y.new_full((len(y),1),.99)
    emb = base.time_embed(t)
    H = torch.cat((.99*B,B.new_zeros(len(y),emb.size(1),B.size(2))),1)
    h,H = differential(base.encoder,torch.cat((.99*y,emb),1),H)
    q,J = differential(gate.query_net,h,H)
    key = gate.scale*gate.expert_embeddings
    return q@key.T,torch.nn.functional.linear(J.transpose(1,2),key).transpose(1,2)


def solve(B,r,J,delta,p,radius,weight,point):
    """Gauss-Newton projection with a weighted, translation-invariant logit discrepancy."""
    mean = lambda a:(p[:,:,None]*a).sum(1,keepdim=True)
    A = J-mean(J)
    b = delta-(p*delta).sum(1,keepdim=True)
    G = B.transpose(1,2)@B
    damping = .01*G.diagonal(dim1=1,dim2=2).mean(1)+1.e-12
    scale = (weight*.05*radius)**2
    adjoint = A.transpose(1,2)*(scale*p[:,None])
    matrix = G+adjoint@A
    rhs = (adjoint@b[:,:,None]).squeeze(2)
    if point:
        rhs = rhs+(B.transpose(1,2)@r[:,:,None]).squeeze(2)
    if B.size(2)==2:
        a,c = matrix[:,0,0]+damping,matrix[:,1,1]+damping
        b = (matrix[:,1,0]+matrix[:,0,1])*.5
        u,v = rhs.unbind(1)
        step = torch.stack((c*u-b*v,a*v-b*u),1)/((a*c-b*b).clamp_min(1.e-30))[:,None]
    else:
        eye = torch.eye(B.size(2),dtype=B.dtype,device=B.device)
        step = torch.linalg.solve(matrix+damping[:,None,None]*eye,rhs[:,:,None]).squeeze(2)
    size = (B@step[:,:,None]).square().sum(1)
    return step*torch.rsqrt(1.+size/(.05*radius)**2)


class Project(nn.Module):
    def __init__(self,source,base,gate,weight,point):
        super().__init__()
        self.source,self.base,self.gate = source,base,gate
        self.weight,self.point = weight,point

    def forward(self,h):
        c = self.source
        z = c(h)
        x,t = h[:,-c.D-1:-1],h[:,-1:]
        y,B = decode_frame(c.branch,c.shared,z)
        score = self.gate(h[:,:-c.D-1].contiguous())
        target,J = scores(self.base,self.gate,y,B)
        p = (score/.5).softmax(1)
        u = solve(B,x-y,J,score-target,p,c.radius,self.weight,self.point)
        ratio = ((1.-t)/t).square()
        alpha = (c.variance+(.01/.99)**2)/(c.variance+ratio).clamp_min(1.e-12)
        return z+alpha.clamp_max(1.)*u


def install(net,weight,point):
    m = copy.deepcopy(net)
    for e in m.moe.experts:
        if not isinstance(e.encoder,Coordinate):
            raise TypeError('Expected the one-step observation encoder.')
        e.encoder = Project(e.encoder,m.autoencoder.base,m.moe.gate.gate,weight,point)
    return m


def models(base):
    return dict(base=base,second=install(base,0.,True),score=install(base,1.,False),
                mild=install(base,.25,True),both=install(base,1.,True))
