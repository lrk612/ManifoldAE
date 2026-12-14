"""Order constraints in a frozen longitudinal frame. All supervision uses training observations."""
import torch
from torch.nn.functional import normalize

from braid_geom import axis,dot,flip,normal,offsets
from chart_boundary import interpolate
from ramp_safe import apply_chart
from verify import encode


def penalty(w,margin,kind):
    """One orientation per window. For a planar code the two choices exhaust the normal line."""
    if w.ndim!=3 or margin.shape!=w.shape[:2] or w.size(-1)<2:
        raise ValueError('Expected transverse vectors and one margin per sample.')
    def cost(s):
        return ((margin-s).relu()/margin.clamp_min(.0004)).square().mean(1)
    if kind=='norm':
        return cost(w.norm(dim=-1))
    if kind!='side':
        raise ValueError('Unknown window objective.')
    # The largest transverse vector provides a reference. The sign is still free.
    i = w.detach().square().sum(-1).argmax(1)
    ref = w.detach().gather(1,i[:,None,None].expand(-1,1,w.size(2)))
    score = dot(w,normalize(ref,dim=-1))
    return torch.minimum(cost(score),cost(-score))


def samples(data,pair,t):
    block = tuple(x[pair][:,:,None,:] for x in data)
    return interpolate(block,t[...,None],'hermite')[0]


def prepare(net,data,bank,key,unit):
    rec = bank[key]
    device = data[0].device
    pair,k,t,u = [rec[a].to(device) for a in ('pair','k','t','axis')]
    if not len(k):
        raise ValueError('No eligible pairs.')
    p = samples(data,pair,t)
    h = torch.cat([encode(net,b.float()) for b in p.flatten(0,2).split(2048)])
    xgap = offsets(p,axis(p)[0]).norm(dim=-1)*unit
    # Avoid arbitrarily strong force from nearly indistinguishable observations.
    margin = .2*xgap.clamp(max=.05)
    W = bank['transform'].to(device)[k]*unit
    return h.view(*p.shape[:3],-1),k,u.float(),margin.float(),W.float()


def transverse(net,h,k,u,margin,W):
    n,b,m,_ = h.shape
    z = apply_chart(net,'encoder',h.flatten(0,2),k.repeat_interleave(b*m))
    delta = z.view(n,b,m,-1)
    v = torch.bmm(delta[:,1]-delta[:,0],W)
    return normal(v,u[:,None])


class Windows:
    @torch.no_grad()
    def __init__(self,net,data,bank,unit,cfg):
        self.pools = {key:prepare(net,data,bank,key,unit)
                      for key in ('observed','latent','latent_random')}
        self.step = torch.zeros(1,dtype=torch.long,device=data[0].device)
        self.draw = {}
        for key,(h,*_) in self.pools.items():
            g = torch.Generator().manual_seed(cfg.seed+3271)
            tape = torch.randint(len(h),(cfg.steps+8,cfg.batch//2),generator=g)
            self.draw[key] = tape.to(h.device)

    def setup(self,mode):
        self.step.zero_()
        self.key = {'observed':'observed','random':'latent_random'}.get(mode,'latent')
        self.kind = 'norm' if mode=='norm' else 'side'

    def __call__(self,net):
        ix = self.draw[self.key].index_select(0,self.step)[0]
        self.step.add_(1)
        batch = [v[ix] for v in self.pools[self.key]]
        w = transverse(net,*batch)
        return penalty(w,batch[3],self.kind).mean()

    @torch.no_grad()
    def score(self,net):
        out = []
        for key,items in self.pools.items():
            w = torch.cat([transverse(net,*args) for args in zip(*(v.split(128) for v in items))])
            out.append(dict(subset=key,n=len(w),flips=int(flip(w).sum()),
                            mean_gap=float(w.norm(dim=2).mean()),mean_margin=float(items[3].mean()),
                            side=float(penalty(w,items[3],'side').mean()),
                            norm=float(penalty(w,items[3],'norm').mean())))
        return out
