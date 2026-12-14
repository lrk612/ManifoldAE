"""Learn a coordinate displacement at observed crossings with the gate and inverse frozen."""
import argparse
import copy
import math

import torch
from torch import nn

from arc_gate import features
from arc_search import knots,options,positions,tracks
from chart_regression import centers
from connected_fit import inputs
from latent_probe import normalize
from pilot import OUT
from receiver_fit import signature
from receiver_sites import archive
from report import table
from scale_fit import build
from spatial_fit import margins
from verify import encode


TAGS = ('point','reach','span')


def interior(scores,k):
    """Zero on every overlap involving chart k, with a flat derivative at its edge."""
    gap = scores[:,k:k+1]-scores
    t = ((gap-.5)/2.).clamp(0.,1.)
    factor = t.square()*(3.-2.*t)
    self_index = torch.arange(scores.size(1),device=scores.device)==k
    return factor.masked_fill(self_index,1.).prod(1,keepdim=True)


class Shift(nn.Module):
    """The decoder still receives only the d coordinates, including at noisy times."""
    def __init__(self,encoder,c,w,coef,gate=None,index=None):
        super().__init__()
        self.original = encoder
        self.gate,self.index = gate,index
        for key,a in [('c',c),('w',w),('coef',coef)]:
            self.register_buffer(key,a)

    def forward(self,h,t=None):
        z = self.original(h)
        t = h[:,-1:]
        ratio = ((1.-t)/t).square()
        v = self.w.square().median()/self.c.size(1)
        weight = ((v+(.01/.99)**2)/(v+ratio)).clamp_max(1.)
        if self.gate is not None:
            weight = weight*interior(self.gate(h),self.index)
        return z+weight*(features(h[:,-self.c.size(1)-1:-1],self.c,self.w)@self.coef)


def directions(z):
    """Choose the least-overlapping signed axis normal to a chord of either hull."""
    if z.ndim!=4 or z.size(1)!=2 or z.size(-1)!=2 or z.size(2)<3:
        raise ValueError('Expect two planar edges with the crossing at index zero.')
    i,j = torch.triu_indices(z.size(2),z.size(2),1,device=z.device)
    v = (z[:,:,i]-z[:,:,j]).flatten(1,2)
    normal = torch.stack([-v[...,1],v[...,0]],2)
    normal = torch.cat([normal,-normal],1)
    length = normal.norm(dim=2)
    valid = length>1.e-12
    if not valid.any(1).all():
        raise ValueError('Degenerate edges.')
    normal = normal/length.clamp_min(1.e-12)[...,None]
    proj = (z.flatten(1,2)@normal.transpose(1,2)).unflatten(1,z.shape[1:3])
    gap = proj[:,0].amin(1)-proj[:,1].amax(1)
    best = gap.masked_fill(~valid,-torch.inf).argmax(1)
    axis = normal[torch.arange(len(z),device=z.device),best]
    value = (z*axis[:,None,None]).sum(3)
    depth = (value[:,1].amax(1)-value[:,0].amin(1)).clamp_min(0.)
    return axis,value,depth


def deficit(value,margin,depth,tag):
    if tag=='span':
        gap = value[:,0].amin(1)-value[:,1].amax(1)
    elif tag in ('point','reach'):
        gap = value[:,0,0]-value[:,1,0]
    else:
        raise ValueError('Unknown separation objective.')
    return (margin+(depth if tag=='reach' else 0.)-gap).relu()


def design(x,edges,p,unit):
    """Make one common feature family and a change-of-variable for all controls."""
    raw = p.flatten(0,2)
    c = centers(p[:,:,0].flatten(0,1),192)
    if not len(c):
        raise ValueError('Coincident observations at every crossing.')
    distance = torch.cdist(c,x)
    near = distance.kthvalue(min(len(x),24),dim=1).values
    spacing = torch.cdist(c,c).kthvalue(min(len(c),2),dim=1).values
    w = torch.maximum(near,spacing).clamp_min(1.e-6/unit)
    A = features(x,c,w)
    H = .1*(A.T@A)/len(A)
    if len(edges):
        M = A[edges[:,0]]-A[edges[:,1]]
        H += .5*(M.T@M)/len(M)
    H.diagonal().add_(1.e-5)
    L = torch.linalg.cholesky(H)
    # ||L^T C||^2 measures drift on the whole chart and along its time edges.
    F = features(raw,c,w)
    G = torch.linalg.solve_triangular(L,F.T,upper=False).T
    return c,w,A,L,G.unflatten(0,p.shape[:3])


def solve(G,axis,value,depth,margin,tag,steps):
    """Accelerated descent for a squared hinge with a quadratic drift penalty."""
    n = len(G)
    # Squaring the worst deficit alone is nonsmooth at a tie. Use all
    # pairwise hinge violations for span, normalized by the number of pairs.
    if tag!='span':
        G = G[:,:,:1]
        value = value[:,:,:1]
    F = G.flatten(0,2)
    scale = torch.linalg.eigvalsh(F.T@F)[-1]/len(F)
    # E||a-b||^2 <= 2E||a||^2 + 2E||b||^2.
    rate = 1./(1.+4.*scale)
    goal = margin+(depth if tag=='reach' else 0.)
    prev = torch.zeros((F.size(1),2),device=F.device,dtype=F.dtype)
    u = prev
    for it in range(steps):
        proj = value+((F@u).view(n,2,-1,2)*axis[:,None,None]).sum(3)
        loss = (goal[:,None,None]-proj[:,0,:,None]+proj[:,1,None,:]).relu()
        weights = torch.stack([-loss.sum(2),loss.sum(1)],1)/loss.numel()
        gradient = F.T@(weights[...,None]*axis[:,None,None]).reshape(-1,2)
        update = u-rate*(u+gradient)
        u,prev = update+it/(it+3.)*(update-prev),update
    return prev


def fit_chart(net,k,x,edges,p,unit,steps):
    expert = net.moe.experts[k]
    def project(q):
        return torch.cat([expert.encoder(encode(net,a)) for a in q.split(1024)])
    z = project(x)
    mean,W = normalize(x,z)
    W = W*unit
    raw = project(p.flatten(0,2))
    arcs = ((raw-mean)@W).view(len(p),2,p.size(2),2)
    direction,value,depth = directions(arcs)
    margin = .1*unit*(p[:,0,0]-p[:,1,0]).norm(dim=1)
    c,w,A,L,G = design(x,edges,p,unit)
    def decode(q):
        return torch.cat([net.autoencoder.decode(expert.decoder(a)) for a in q.split(1024)])
    y = decode(z)
    old = (y-x).norm(dim=1)*unit
    for tag in TAGS:
        weights = solve(G,direction,value,depth,margin,tag,steps)
        coef = torch.linalg.solve_triangular(L.T,weights,upper=True)@torch.linalg.inv(W)
        if not torch.isfinite(coef).all():
            raise ValueError('Nonfinite coordinate update.')
        updated = decode(z+A@coef)
        err = (updated-x).norm(dim=1)*unit
        delta = (G.flatten(0,2)@weights).view_as(arcs)
        actual = value+(delta*direction[:,None,None]).sum(3)
        gap = actual[:,0].amin(1)-actual[:,1].amax(1)
        point = actual[:,0,0]-actual[:,1,0]
        record = dict(tag=tag,expert=k,n=len(x),edges=len(edges),kernels=len(c),roots=len(p),
                      depth=float(depth.median()),margin=float(margin.median()),
                      moved=int((point>1.e-9).sum()),hit=int((point>=margin).sum()),
                      separated=int((gap>1.e-9).sum()),clear=int((gap>=margin).sum()),
                      before=int((old>.05).sum()),after=int((err>.05).sum()),
                      lost=int(((old<=.05)&(err>.05)).sum()),
                      drift=float((updated-y).norm()*unit/math.sqrt(len(x))),
                      deficit=float(deficit(actual,margin,depth,tag).square().mean().sqrt()))
        yield tag,dict(c=c.cpu(),w=w.cpu(),coef=coef.cpu()),record

def load(base,x,folder,tags=TAGS):
    saved = torch.load(OUT/folder/'separation.pth',map_location='cpu',weights_only=True)
    if saved['signature']!=signature(base,x):
        raise ValueError('Training set or chart weights changed.')
    bank = dict(base=base)
    for tag in tags:
        net = copy.deepcopy(base)
        for k,state in saved['layers'][tag].items():
            e = net.moe.experts[k]
            gate = net.moe.gate if tag in saved.get('interior',()) else None
            e.encoder = Shift(e.encoder,gate=gate,index=k,**{f:v.to(x.device) for f,v in state.items()})
        bank[tag] = net
    return bank


def active(net,k,p):
    return (margins(net,encode(net,p))[:,k]>0).view(-1,2).all(1)


@torch.no_grad()
def train(cfg):
    if not cfg.train or cfg.steps<=0:
        raise ValueError('Fit only on training arcs with a positive iteration count.')
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    raw,_,x,scale,_,ds = inputs(cfg)
    base = build(raw,x,cfg.fit)['base'].double()
    unit = scale/math.sqrt(x.size(1))
    (_,v), = tracks(cfg,x,ds)
    (pts,ids,data),cache = archive(base,v,cfg.search,'train')
    mask = margins(base,encode(base,pts))>0
    layers,records = {t:{} for t in TAGS},[]
    for k,(pair,t) in enumerate(cache):
        if not len(t):
            continue
        roots = positions(data,pair,t)
        good = active(base,k,roots)
        if not good.any():
            continue
        segment = tuple(q[pair[good].flatten()] for q in data)
        curves = knots(segment,4).unflatten(0,(-1,2))
        intersection = roots.view(-1,2,pts.size(1))[good]
        p = torch.cat([intersection[:,:,None],curves],2)
        here = mask[:,k]
        left = ids[here[ids]&here[ids+1]]
        order = here.long().cumsum(0)-1
        edges = torch.stack([order[left],order[left+1]],1)
        for tag,state,r in fit_chart(base,k,pts[here],edges,p,unit,cfg.steps):
            layers[tag][k] = state
            records.append(r)
            print(k,tag,r['roots'],r['hit'],r['separated'],r['lost'],round(r['drift'],7),flush=True)
    torch.save(dict(layers=layers,signature=signature(base,x)),dest/'separation.pth')
    table(dest/'fit.csv',records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--search',required=True)
    p.add_argument('--steps',type=int,default=300)
    train(options(p))
