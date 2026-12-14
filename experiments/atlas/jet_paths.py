"""Local trajectories in powers of time measured from each edge's left frame."""
import torch


def stencil(points,ids,degree):
    """Interpolate at most degree+1 consecutive observations in the same run."""
    if degree not in (1,3,5):
        raise ValueError('Expected degree 1, 3 or 5.')
    if points.ndim!=2 or not points.is_floating_point() or ids.ndim!=1 or ids.dtype!=torch.long:
        raise ValueError('Expected floating observations and a vector of left frame IDs.')
    if not len(ids):
        return points.new_empty((0,degree+1,points.size(1)))
    gaps = ids.diff(prepend=ids[:1]-2,append=ids[-1:]+2)
    if (gaps<=0).any() or ids[0]<0 or ids[-1]+1>=len(points):
        raise ValueError('Expected increasing edge IDs with both endpoints present.')
    # A missing edge marks the end of a trajectory. Bounds include the final frame.
    first = torch.where(gaps[:-1]>1,ids,0).cummax(0).values
    end = torch.where(gaps[1:]>1,ids+1,len(points))
    last = end.flip(0).cummin(0).values.flip(0)
    start = (ids-degree//2).minimum(last-degree).maximum(first)
    nodes = start[:,None]+torch.arange(degree+1,device=ids.device)

    # Newton differences on a unit grid. Padded nodes never enter a valid order.
    y = points[nodes.minimum(last[:,None])]
    terms = [y[:,0]]
    for j in range(1,degree+1):
        y = y.diff(dim=1)/j
        terms.append(torch.where(nodes[:,j:j+1]<=last[:,None],y[:,0],0.))
    # Expand each nested product by multiplying by t + (left - node_j).
    c = terms[-1][:,None]
    for j in reversed(range(degree)):
        shift = (ids-nodes[:,j]).to(points)[:,None,None]
        low = torch.cat([terms[j][:,None],c[:,:-1]],1)+shift*c
        c = torch.cat([low,c[:,-1:]],1)
    return torch.cat([points[ids,None],c[:,1:]],1)


def hermite(packed):
    """Express chart_boundary.interpolate(..., 'hermite') in the same basis."""
    x,y,u,v = packed[2]
    d = y-x
    return torch.stack([x,u,3*d-2*u-v,u+v-2*d],1)


def evaluate(coeff,t):
    """Evaluate values and time derivatives at (N,1) or broadcast (N,P,1) times."""
    if not torch.is_tensor(t):
        t = coeff.new_tensor(t)
    if t.ndim==1:
        t = t[:,None]
    if t.ndim==3:
        coeff = coeff[:,None]
    terms = coeff.unbind(-2)
    value,velocity = terms[-1],0.
    for a in reversed(terms[:-1]):
        velocity = velocity*t+value
        value = value*t+a
    return value,velocity
