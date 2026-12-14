"""Route variation on five ordered samples of each observed time edge."""
import torch


def excess(scores):
    """Sum of consecutive probability TVs minus endpoint TV, one value per edge."""
    if scores.ndim!=3 or scores.size(1)!=5 or not scores.size(2) or not scores.is_floating_point():
        raise ValueError('Expected floating-point scores of shape (edges, 5, experts).')
    delta = scores.softmax(2).diff(dim=1)
    # For each component, (rise + fall - |rise - fall|)/2 = min(rise,fall).
    # This form is nonnegative without subtracting nearly equal path lengths.
    rise = delta.relu().sum(1)
    fall = (-delta).relu().sum(1)
    return torch.minimum(rise,fall).sum(1)


@torch.no_grad()
def diagnostics(scores):
    """Check both owners at both endpoints of each change. Empty edges give zero totals."""
    path = excess(scores)
    if not torch.isfinite(path).all():
        raise ValueError('Nonfinite path variation.')
    owner = scores.argmax(2)
    switches = owner[:,1:]!=owner[:,:-1]
    i,j = torch.where(switches)
    left,right = owner[i,j],owner[i,j+1]
    # On its own side each owner is a maximizer. Only the other score can leave.
    a = scores[i,j,left]-scores[i,j,right]
    b = scores[i,j+1,right]-scores[i,j+1,left]
    return dict(edges=len(scores),hidden=int((owner[i,0]==owner[i,-1]).sum()),
                multi=int((switches.sum(1)>1).sum()),changes=len(i),
                thin=int((torch.maximum(a,b)>=.5).sum()),
                excess=float(path.mean()) if len(path) else 0.)
