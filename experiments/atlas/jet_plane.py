"""Estimate the local direction transverse to motion using other observed edges."""
import torch


@torch.no_grad()
def transverse(x,dx,ids,count=16):
    """Return a transverse vector of speed ||dx|| and its share of residual energy.

    Neighbor displacements are based at x[i], with no recentering at their mean.
    The sign of each principal direction is arbitrary.
    """
    if (x.ndim!=2 or dx.shape!=x.shape or ids.shape!=(len(x),) or
            x.dtype!=torch.double or dx.dtype!=x.dtype or count<0):
        raise ValueError('Expected double midpoints, matching velocities and one ID per edge.')
    n = len(x)
    dy,share = torch.zeros_like(dx),x.new_zeros(n)
    if n<2 or not count:
        return dy,share

    # Bound the distance and ID masks. Only the selected edges need D-vectors.
    block = max(1,min(512,4194304//n))
    for start in range(0,n,block):
        sl = slice(start,start+block)
        dist = torch.cdist(x[sl],x,compute_mode='donot_use_mm_for_euclid_dist')
        dist.masked_fill_((ids[sl,None]-ids).abs()<=1,torch.inf)
        val,j = dist.topk(min(count,n-1),largest=False)
        del dist
        delta = x[j]-x[sl,None]
        delta.masked_fill_(~torch.isfinite(val)[...,None],0.)
        energy = delta.square().sum((1,2))
        speed = dx[sl].norm(dim=1)
        u = dx[sl]/torch.where(speed>0,speed,1.)[:,None]
        residual = delta-(delta@u[...,None])*u[:,None]

        # The neighbor Gram matrix has the same nonzero spectrum as the scatter.
        gram = residual@residual.transpose(1,2)
        total = gram.diagonal(dim1=1,dim2=2).sum(1)
        eig,V = torch.linalg.eigh(gram)
        v = (residual.transpose(1,2)@V[:,:,-1:]).squeeze(-1)
        v = v-(v*u).sum(1,keepdim=True)*u
        length = v.norm(dim=1)
        # Reject cancellation noise from a nearly one-dimensional neighborhood.
        valid = (speed>0)&(total>1.e-12*energy)&(length>0)
        scale = torch.where(valid,speed/length,0.)
        dy[sl] = v*scale[:,None]
        share[sl] = torch.where(valid,(eig[:,-1]/total).clamp(0.,1.),0.)
    return dy,share
