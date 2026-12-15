"""Teach a source chart to keep its reconstruction in a neighbouring chart."""
import torch

from cross_derivative import feature, local, ordered
from pilot import neighbors


def _gap(score,dst):
    return score.amax(1)-score.gather(1,dst[:,None])[:,0]


@torch.no_grad()
def rim_points(net,x,score):
    """Bracket target membership changes, not just changes of the winning chart."""
    empty = score.new_empty(0,dtype=torch.long)
    if len(x)<2:
        return x[:0],empty,empty
    nbr = neighbors(x,min(8,len(x)-1))
    inside = score>score.amax(1,keepdim=True)-.5
    i,col,dst = (inside[:,None]!=inside[nbr]).nonzero().T
    if not len(i):
        return x[:0],empty,empty
    # Deduplicate symmetric edges, with one bracket per target.
    j = nbr[i,col]
    i,j,dst = torch.stack((torch.minimum(i,j),torch.maximum(i,j),dst),1).unique(dim=0).T
    left = inside[i,dst]
    lo,hi = x[torch.where(left,i,j)],x[torch.where(left,j,i)]
    for _ in range(16):
        mid = (lo+hi)*.5
        keep = _gap(net.moe.gate(feature(net,mid)),dst)<.5
        lo,hi = torch.where(keep[:,None],mid,lo),torch.where(keep[:,None],hi,mid)
    logits = net.moe.gate(feature(net,lo))
    gap = _gap(logits,dst)
    mask = logits>logits.amax(1,keepdim=True)-.5
    mask.scatter_(1,dst[:,None],False)
    row,src = (mask & ((gap>.4)&(gap<.5))[:,None]).nonzero().T
    return lo[row],src,dst[row]


def sensitivity(net,x,dst,scale):
    # Exclude the target itself, otherwise the gradient vanishes whenever it wins.
    with torch.enable_grad():
        points = x.detach().requires_grad_(True)
        score = net.moe.gate(feature(net,points))
        other = score.scatter(1,dst[:,None],-torch.inf).amax(1)
        contrast = other-score.gather(1,dst[:,None])[:,0]
        normal, = torch.autograd.grad(contrast.sum(),points)
    return (normal.norm(dim=1)*scale.sqrt()).clamp_min(1.)


class DomainGuard:
    @torch.no_grad()
    def __init__(self,net,x,h,idx,k,scale,seed,mode):
        if mode not in ('rim','hinge','plain'):
            raise ValueError(mode)
        self.mode,self.scale = mode,scale
        score = net.moe.gate(h)
        row,src,dst = ordered(score).T
        extra,i,j = rim_points(net,x,score)
        self.observed,self.rim = len(row),len(i)
        self.fallback = int(not (self.observed or self.rim))
        if self.fallback:
            # No overlap: apply the same additional reconstruction in every arm.
            row,src,dst = idx,k,k
        self.src = torch.cat((src,i))
        self.dst = torch.cat((dst,j))
        self.points = torch.cat((x[row],extra))
        self.features = torch.cat((h[row],feature(net,extra) if len(extra) else h[:0]))
        # Spend half the additional slots on real points if both pools exist.
        rng = torch.Generator(device=x.device).manual_seed(seed+2718)
        n = len(idx)
        m = n//2 if self.rim and self.observed else (0 if self.rim else n)
        slots = [torch.randint(a,b,(count,),device=x.device,generator=rng)
                 for a,b,count in [(0,len(row),m),(len(row),len(self.src),n-m)] if count]
        self.bank = torch.cat(slots)[torch.randperm(n,generator=rng,device=x.device)]
        if mode=='rim' and not self.fallback:
            self.norm = sensitivity(net,self.points,self.dst,scale)

    def loss(self,net,h,a):
        # The bank already stores h at measured points and at the added brackets.
        ids = self.bank[a[:32]]
        src,dst = self.src[ids],self.dst[ids]
        z = local([e.encoder for e in net.moe.experts],src,self.features[ids,None])
        y = net.autoencoder.decode(local([e.decoder for e in net.moe.experts],src,z)[:,0])
        clean = .25*(y-self.points[ids]).square().sum(1).mean()/self.scale
        if self.fallback or self.mode=='plain':
            return clean
        gap = _gap(net.moe.gate(feature(net,y)),dst)
        if self.mode=='hinge':
            return clean+.01*(gap-.4).relu().square().mean()
        # Approximate inward distance in units of the training RMS radius.
        norm = self.norm[ids]
        margin = (.001*norm).clamp_max(.1)
        return clean+4*((gap-.5+margin).relu()/norm).square().mean()
