"""Can signed local changes be learned by refitting only the coordinate readout?"""
import torch
from torch import nn

from pair_eval import run
from pair_kernel import readout
from pair_model import arguments,restore
from verify import encode


def solve(a,y,w,nbr,strength,ridge=1.e-6):
    """Weighted node error plus relative secant error inside a fixed graph chart."""
    a,y,w = a.double(),y.double(),w.double()
    keep = w>0
    if not keep.any() or (w<0).any():
        raise ValueError('Expected nonnegative weights and a nonempty chart.')
    root = (w/w.sum()).sqrt()[:,None]
    x,r = a*root,y*root
    gram,rhs = x.T@x,x.T@r
    penalty = ridge*gram.diagonal().mean()
    gram.diagonal().add_(penalty)
    if strength:
        i,j = torch.where(keep[:,None]&keep[nbr])
        j = nbr[i,j]
        dw = torch.minimum(w[i],w[j])
        dy = y[i]-y[j]
        # Floor at the lower quartile of positive reference edge lengths.
        length = dy.norm(dim=1)
        if not (length>0).any():
            raise ValueError('No positive-length reference edge in this chart.')
        floor = length[length>0].quantile(.25)
        scale = (strength*dw/dw.sum()).sqrt()/length.clamp_min(floor)
        for m in torch.arange(len(i),device=i.device).split(2048):
            v = (a[i[m]]-a[j[m]])*scale[m,None]
            gram.addmm_(v.T,v)
            rhs.addmm_(v.T,dy[m]*scale[m,None])
    return torch.linalg.solve(gram,rhs)


class Coordinates(nn.Module):
    def __init__(self,features,quad):
        super().__init__()
        self.features = features
        size = 32 if quad else 0
        self.register_buffer('index',torch.triu_indices(size,size,device=next(features.parameters()).device))
        self.register_buffer('W',None)

    def design(self,h):
        i,j = self.index
        f = [self.features(h).double(),torch.ones_like(h[:,:1]).double()]
        if i.numel():
            # Regularized whitening orders channels by ascending eigenvalue.
            q = h[:,-32:].double()
            f.append(q[:,i]*q[:,j])
        return torch.cat(f,1)

    def forward(self,h):
        return (self.design(h)@self.W).to(h)


@torch.no_grad()
def fit(p,cfg,mode,folder):
    net = restore(p,cfg,'point',folder)
    x = p.raw[p.order]
    h = torch.cat([encode(net,b) for b in x.split(64)])
    for k,e in enumerate(net.moe.experts):
        coords = Coordinates(e.encoder[:-1],mode.startswith('quad'))
        coords.W = solve(coords.design(h),p.ref[:,k],p.weight[:,k],p.nbr,
                         .01 if mode.endswith('slope') else 0.)
        e.encoder = coords.eval()
    return readout(net,p)


if __name__=='__main__':
    cfg = arguments()
    cfg.modes = ('refit','slope','quad','quad_slope')
    run(cfg,fit,'slope')
