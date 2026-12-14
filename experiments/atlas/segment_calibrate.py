"""Train the gate to keep a decoded switch inside both participating charts."""
import argparse
import copy
import math

import torch
from torch import nn

from arc_search import options,tracks
from chart_boundary import branches
from connected_fit import inputs
from landing_check import locations
from pilot import OUT
from receiver_fit import signature
from report import table
from scale_fit import build
from segment_route import radial,restore
from verify import encode


def directional(x,c,w,axis):
    """Gaussian times a linear coordinate along the decoder displacement."""
    kernel = radial(x,c,w)
    normal = (x-c[:1])@axis.T-((c-c[:1])*axis).sum(1)
    return kernel*normal


def update(offset,correction):
    # If |offset| <= 4, even the largest additional change stays inside [-4,4].
    return 1.5*(1.-(offset/4.).square())*torch.tanh(correction)


class Transport(nn.Module):
    """At inference only the original scores, current noisy observation and time are used."""
    def __init__(self,gate,ref,c,w,axis,coef):
        super().__init__()
        self.gate,self.ref = gate,ref
        for name,val in dict(c=c,w=w,axis=axis,coef=coef).items():
            self.register_buffer(name,val)

    def forward(self,h):
        old = self.gate(h)
        if not len(self.c):
            return old
        t = h[:,-1:]
        x = h[:,-1-self.c.size(1):-1]
        var = self.w.square().median()/x.size(1)
        gain = ((var+(.01/.99)**2)/(var+((1.-t)/t).square())).clamp_max(1.)
        a = directional(x,self.c,self.w,self.axis)@self.coef
        return old+gain*update(old-self.ref(h),a)


def attach(base,start,params):
    c,w,axis,coef = (q.to(next(base.parameters())) for q in params)
    if (w.shape!=(len(c),) or axis.shape!=c.shape or coef.shape!=(len(c),base.moe.n_experts)
            or not (w>0).all() or any(not torch.isfinite(q).all() for q in (c,w,axis,coef))):
        raise ValueError('Invalid transport basis.')
    net = copy.deepcopy(start)
    net.moe.gate = Transport(net.moe.gate,copy.deepcopy(base.moe.gate),c,w,axis,coef)
    return net.eval()


@torch.no_grad()
def sites(net,runs,unit):
    """Keep both directions only where both charts reconstruct the point accurately."""
    groups = []
    for path in runs:
        for tag,x,i,j in locations(net,path):
            p = i<j
            ij = torch.stack((i[p],j[p]),1)
            y = branches(net,x[p],ij)
            ok = (y-x[p,None]).norm(dim=2).amax(1)*unit<=.05
            if ok.any():
                groups.append((x[p][ok],ij[ok],y[ok],ok[ok].fill_(tag=='tie')))
    if groups:
        return tuple(map(torch.cat,zip(*groups)))


def normal(v,c,train,d):
    """Remove components along the local uncentered PCA basis at each site."""
    if not 0<d<=min(16,len(train),train.size(1)):
        raise ValueError('Invalid tangent dimension.')
    residual = []
    for a,b in zip(c.split(128),v.split(128)):
        dist = torch.cdist(a,train,compute_mode='donot_use_mm_for_euclid_dist')
        ids = dist.topk(min(16,len(train)),largest=False).indices
        delta = train[ids]-a[:,None]
        eig,U = torch.linalg.eigh(delta@delta.mT)
        vals = eig[:,-d:]
        ok = vals[:,0]>eig[:,-1]*1.e-12
        T = (U[:,:,-d:].mT@delta)/vals.clamp_min(torch.finfo(vals.dtype).tiny).sqrt()[:,:,None]
        T = torch.where(ok[:,None,None],T,0.)
        residual.append(b-((b[:,None]@T.mT)@T).squeeze(1))
    return torch.cat(residual)


def basis(x,pair,y,train,limit=1024,d=None):
    # Place at most one feature per directed training event. Sampling is label blind.
    c = x.repeat_interleave(2,dim=0)
    v = y.flatten(0,1)-c
    ij = pair.repeat_interleave(2,dim=0)
    idx = torch.randperm(len(c),generator=torch.Generator().manual_seed(1))[:limit].to(c.device)
    c,v,ij = c[idx],v[idx],ij[idx]
    w = torch.cat([torch.cdist(u,train,compute_mode='donot_use_mm_for_euclid_dist')
                   .kthvalue(min(16,len(train)),dim=1).values for u in c.split(256)])
    size = v.norm(dim=1)
    w = torch.maximum(w,size).clamp_min(1.e-8)
    if d is not None:
        v = normal(v,c,train,d)
    axis = v/(size.clamp_min(1.e-12)*torch.maximum(size,.1*w))[:,None]
    return c,w,axis,ij


def deficit(scores,pair,slack):
    """Positive iff either required expert is outside its prescribed margin."""
    return (scores.amax(-1)-scores.gather(-1,pair).amin(-1)-(.5-slack)).relu()


def target_loss(scores,pair,tie):
    # Average the two populations separately. Clamp only the slope of large losses.
    gap = deficit(scores,pair,.08)
    cost = torch.where(gap<.5,gap.square(),gap-.25)
    return sum((cost*u).sum()/u.sum().clamp_min(1) for u in (tie,~tie))


def fit(base,start,runs,unit,steps=120,refresh=True,*,d=None,guard=None):
    event = sites(start,runs,unit)
    train = torch.cat([v.flatten(0,1) for v in runs])
    K = start.moe.n_experts
    if event is None:
        return (train[:0],train[:0,0],train[:0],train.new_empty((0,K))),dict(
            events=0,ties=0,kernels=0,loss=0.,change=0.)
    c,w,axis,allowed = basis(*event[:3],train,d=d)
    mask = torch.zeros(len(c),K,device=c.device).scatter_(1,allowed,1.)

    @torch.no_grad()
    def design(x):
        a,old,delta = [],[],[]
        for pts in x.split(1024):
            h = encode(start,pts)
            s = start.moe.gate(h)
            offset = s-base.moe.gate(h)
            a.append(directional(pts,c,w,axis).float())
            old.append(s.float())
            delta.append(offset.float())
        return tuple(map(torch.cat,(a,old,delta)))

    def shift(data):
        a,_,offset = data
        return update(offset,a@(coef*mask))

    @torch.no_grad()
    def targets(batch):
        x,idx,y,tie = batch
        q = torch.cat((x[:,None],y),1)
        return design(q.flatten(0,1)),idx,tie

    anchors = design(train)
    protect = guard(design) if guard is not None else None
    initial = targets(event)
    active = [initial]
    coef = torch.zeros_like(mask,requires_grad=True)
    opt = torch.optim.Adam([coef],lr=.008)
    with torch.enable_grad():
        for it in range(steps):
            if refresh and it and it%40==0:
                net = attach(base,start,(c,w,axis,(coef*mask).detach()))
                extra = sites(net,runs,unit)
                active = [initial] if extra is None else [initial,targets(extra)]
            opt.zero_grad(set_to_none=True)
            loss = 0.
            for data,pair,tie in active:
                delta = shift(data).view(len(pair),3,K)
                pred = data[1].view_as(delta)+delta
                idx = pair.repeat_interleave(2,dim=0)
                landing = target_loss(pred[:,1:].flatten(0,1),idx,tie.repeat_interleave(2))
                # Keep the old switch and overlap scores fixed as closely as possible.
                anchor = delta[:,0].square().sum(1).mean()
                loss = loss+(landing+2.*anchor)/len(active)
            dx = shift(anchors)
            cost = loss+.5*dx.square().sum(1).mean()+.001*coef.square().sum()/len(c)
            if protect is not None:
                cost = cost+protect(shift)
            cost.backward()
            opt.step()
    params = (c,w,axis,(coef.detach()*mask).to(c))
    record = dict(events=len(event[0]),ties=int(event[-1].sum()),kernels=len(c),
                  loss=float(loss.detach()),change=float(dx.detach().abs().max()))
    return params,record

SOURCES = dict(seam='base',static='span',joint='span')


def models(base,x,folder,calib):
    bank = restore(base,x,folder)
    data = torch.load(OUT/calib/'transport.pth',map_location='cpu',weights_only=True)
    if data['sources']!={k:signature(net,x) for k,net in bank.items()}:
        raise ValueError('Different arc or chart weights.')
    for tag,key in SOURCES.items():
        bank[tag] = attach(base,bank[key],data['params'][tag])
    return bank


@torch.no_grad()
def run(cfg):
    if not cfg.train or cfg.sample:
        raise ValueError('Only train on observed training sequences.')
    raw,_,x,scale,_,ds = inputs(cfg)
    base = build(raw,x,cfg.fit)['base'].double().eval()
    bank = restore(base,x,cfg.routes)
    unit = scale/math.sqrt(x.size(1))
    (_,paths), = tracks(cfg,x,ds)
    runs = [p.double() for p in paths]
    folder = OUT/cfg.tag
    folder.mkdir(parents=True,exist_ok=False)
    params,rows = {},[]
    for tag,src in SOURCES.items():
        state,row = fit(base,bank[src],runs,unit,refresh=tag!='static')
        attach(base,bank[src],state)
        params[tag] = tuple(q.cpu() for q in state)
        rows.append(dict(tag=tag,source=src,**row))
        print(rows[-1],flush=True)
    torch.save(dict(sources={k:signature(net,x) for k,net in bank.items()},params=params),
               folder/'transport.pth')
    table(folder/'fit.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--routes',required=True)
    run(options(p))
