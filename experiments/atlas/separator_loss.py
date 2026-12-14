"""Keep the order of two observed segments, or their signed transverse response."""
import torch

from arc_search import pack
from learn import experts
from separator_geom import candidates,dot,gap,observe
from separator_rank import contains,keys,mine
from verify import encode


MODES = ('base','point','secant','order','slope','focus')


def relative(y,x):
    """All nine cross-segment secants for exactly the same six observations."""
    def diff(p):
        return p[:,1,None]-p[:,0,:,None]
    return (diff(y-x).square().sum(-1)/diff(x).square().sum(-1)).mean()


def signed(y,h,n,dh):
    """Chain rule for n^T D R n, with the frozen encoder's JVP precomputed."""
    g, = torch.autograd.grad((n*y).sum(),h,create_graph=True)
    return dot(g,dh)


def direction(net,k,x,normal):
    pair = x.flatten(0,1)
    n = normal.repeat_interleave(2,0)
    u = torch.func.jvp(lambda p:encode(net,p),(pair,),(n,))[1]
    d = u.view(len(k),2,-1)
    return d


@torch.no_grad()
def bank(model,x,runs,unit):
    packed = pack(runs)
    observed = observe(packed,runs,unit)
    pair,k,n,d,h = candidates(model,observed)
    samples = observed[0]
    early = mine(model,x,packed,unit)
    keep = ~contains(early['all'],keys(k,packed[1][pair],len(packed[0])))
    pair,k,n,d = (v[keep] for v in (pair,k,n,d))
    if not len(k):
        raise ValueError('Empty training bank.')
    dh = []
    score = torch.empty_like(d)
    for a in range(0,len(k),2048):
        b = slice(a,a+2048)
        dh.append(direction(model,k[b],samples[pair[b],1],n[b]))
    dh = torch.cat(dh)
    for j,m in enumerate(model.moe.experts):
        def decode(p):
            return model.autoencoder.decode(m(p)[0])
        for i in torch.where(k==j)[0].split(2048):
            if len(i):
                v = h[pair[i],1].flatten(0,1)
                u = torch.func.jvp(decode,(v,),(dh[i].to(v).flatten(0,1),))[1]
                score[i] = dot(n[i,None],u.view(len(i),2,-1)).mean(1)
    if not torch.isfinite(score).all():
        raise ArithmeticError('Invalid signed response.')
    risk = score.argsort(stable=True)[:len(k)//10]
    return samples.float(),h.float(),pair,k,n.float(),d.float(),dh.float(),risk


class Separation:
    def __init__(self,bank,mode,unit,cfg):
        if mode not in MODES[1:]:
            raise ValueError('Unknown training mode.')
        self.mode,self.unit = mode,unit
        self.x,self.h,self.pair,self.k,self.n,self.d,self.dh,risk = bank
        count = cfg.batch//6
        if count<2 or not len(risk):
            raise ValueError('Insufficient batch or risk population.')
        self.row = torch.arange(6*count,device=self.x.device)
        rng = torch.Generator().manual_seed(357+cfg.seed)
        tape = torch.randint(len(self.k),(cfg.steps+8,count),generator=rng)
        if mode=='focus':
            tape[:,1::2] = risk.cpu()[torch.randint(len(risk),tape[:,1::2].shape,generator=rng)]
        self.tape = tape.to(self.x.device)
        self.step = self.k.new_zeros(1)

    def draw(self,net):
        i = self.tape.index_select(0,self.step)[0]
        self.step.add_(1)
        pair = self.pair[i]
        x = self.x[pair]
        h = self.h[pair].detach().requires_grad_(self.mode in ('slope','focus'))
        k = self.k[i,None].expand(-1,6).reshape(-1)
        v = experts(net.moe,h.flatten(0,2))[0][self.row,k]
        y = net.autoencoder.decode(v).view_as(x)
        return i,x,h,y

    def __call__(self,net):
        i,x,h,y = self.draw(net)
        rec = (y-x).square().sum(-1).mean()*self.unit**2
        if self.mode=='point':
            return rec
        if self.mode=='secant':
            penalty = relative(y,x)
        elif self.mode=='order':
            p = gap(y,self.n[i])/self.d[i]
            # Pseudo-Huber bounds the influence of very short observed separations.
            penalty = 2*((1.+(.25-p).relu().square()).sqrt()-1.).mean()
        else:
            p = signed(y[:,:,1],h,self.n[i,None],self.dh[i][:,:,None])[:,:,1]
            penalty = (.25-p).relu().square().mean()
        return rec+.05**2*penalty
