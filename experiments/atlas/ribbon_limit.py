"""Linear gate constraints with a feasible origin on a frozen training screen."""
import torch


def inactive(scores,labels):
    """Keep one witness against each initially inactive root. Flatten endpoints in pairs."""
    if scores.ndim!=3 or scores.size(1)!=2 or scores.size(2)<2 or labels.shape!=(len(scores),):
        raise ValueError('Expected two endpoints and one chart ID per root.')
    rival,owner = scores.max(2)
    old = scores.gather(2,labels[:,None,None].expand(-1,2,1)).squeeze(2)
    gap,side = (rival-old).max(1)
    r = torch.where(gap>=.5)[0]
    # delta_source - delta_winner must leave the original score gap at least .5.
    return 2*r+side[r],labels[r],owner[r,side[r]],gap[r]-.5


def shared(scores,pair):
    """Keep each original joint membership against every possible new winner."""
    if scores.ndim!=2 or pair.shape!=(len(scores),2):
        raise ValueError('Expected two incident charts per landing.')
    slack = .5+scores.gather(1,pair)[:,:,None]-scores[:,None,:]
    good = slack.amin((1,2))>0
    rival = torch.arange(scores.size(1),device=scores.device)
    r,j,k = torch.where(good[:,None,None]&(rival!=pair[:,:,None])&(slack<3.))
    return r,k,pair[r,j],slack[r,j,k]


def inequalities(design,gain,spec):
    """Pack A_i (p_i V[:,j_i] - q_i V[:,k_i]) <= b_i. V lies in [-1,1]."""
    r,j,k,slack = spec
    p,q = gain[r,j],gain[r,k]
    b = slack-torch.minimum(.5*slack,slack.new_tensor(.03))
    use = (p+q)*design.sum(1)[r]>b
    return design[r[use]],j[use],k[use],p[use],q[use],b[use]


def residual(walls,V):
    A,j,k,p,q,b = walls
    y = A@V
    return p*y.gather(1,j[:,None]).flatten()-q*y.gather(1,k[:,None]).flatten()-b


@torch.no_grad()
def project(walls,V,cycles=24):
    """Simultaneous projections on violated rows followed by a feasible radial safeguard."""
    if not torch.isfinite(V).all():
        raise ValueError('Nonfinite coefficients.')
    V = V.clamp(-1.,1.)
    A,j,k,p,q,b = walls
    if (b<0).any() or (j==k).any():
        raise ValueError('Infeasible origin or invalid pair.')
    if not len(A):
        return V,1.
    norm = (p.square()+q.square())*A.square().sum(1)
    # Corrections against old constraints may activate others. Always rescan the full set.
    for _ in range(cycles):
        violation = residual(walls,V)
        active = torch.where(violation>0)[0]
        if not len(active):
            return V,1.
        # Batched normalized projection. The adaptive step length prevents duplicate
        # or nearly parallel inequalities from multiplying the correction.
        U = A[active]
        a,c = p[active],q[active]
        row = V.new_zeros(len(active),V.size(1))
        row.scatter_(1,j[active,None],a[:,None])
        row.scatter_(1,k[active,None],-c[:,None])
        weights = violation[active]/norm[active].clamp_min(1.e-20)
        direction = U.T@(row*weights[:,None])
        length = (weights@violation[active])/direction.square().sum().clamp_min(1.e-24)
        V = (V-1.65*length*direction).clamp(-1.,1.)
    need = residual(walls,V)
    use = need>0
    factor = float((b[use]/(b[use]+need[use])).min())*.999 if use.any() else 1.
    return V*factor,factor
