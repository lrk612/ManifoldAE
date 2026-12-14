"""Regularize a coupled seam fit by changes along observed in-chart secants."""
import copy
import math

import torch

from arc_search import tracks
from landing_fit import fraction,pairs
from pilot import OUT
from report import table
from spatial_fit import margins
from verify import encode
from weld_fit import config,contacts,layers,point_loss,prepare,samples,saved,source
from weld_system import coupling,directions,moments,solve


TAGS = ('unit','slope','secant','safe')


def local_edges(x,neighbors=16):
    """Directed same-chart neighbors. Discard exact copies and the point itself."""
    n = len(x)
    if n<2 or neighbors<1:
        raise ValueError('Need distinct samples and a positive neighbor count.')
    for first in range(0,n,256):
        u = x[first:first+256]
        dist = torch.cdist(u,x,compute_mode='donot_use_mm_for_euclid_dist')
        dist.masked_fill_(dist<=1.e-12,torch.inf)
        v,idx = dist.topk(min(neighbors,n-1),largest=False)
        a,b = torch.where(torch.isfinite(v))
        yield a+first,idx[a,b],v[a,b]


def smooth(systems,train,length):
    """Quadratic penalty on differences of the correction or of the final residual."""
    size = sum(len(m.c) for m,*_ in systems)
    H,g = train.new_zeros(size,size),train.new_zeros(size,train.size(1))
    start = count = 0
    for m,z,x,y,_,_ in systems:
        F = m.design(z)
        r = y-x
        sl = slice(start,start+len(m.c))
        if len(x)>1:
            for i,j,dist in local_edges(x):
                M,q = moments(F[i]-F[j],r[i]-r[j],(length/dist).square())
                H[sl,sl] += M
                g[sl] += q
                count += len(i)
        start = sl.stop
    if not count:
        raise ValueError('No nonzero training secants.')
    return H/count,g/count


def stable(net,systems,pts,weight,data,length):
    pair = coupling(*contacts(net,systems,pts),weight,1.)
    d = systems[0][1].size(1)
    Q = directions(data,pts,d)
    scale = length/math.sqrt(d)
    derivative = []
    for axis in Q.unbind(1):
        v = torch.nn.functional.normalize(axis,dim=1)*scale
        derivative.append(coupling(*contacts(net,systems,pts,v),weight,1.))
    gram,g = smooth(systems,data,length)
    core = [point_loss(systems,data),pair,*derivative]
    return dict(unit=solve(*core),slope=solve(*core,(gram,torch.zeros_like(g))),
                secant=solve(*core,(gram,g)))


def membership(net,x):
    return torch.cat([margins(net,encode(net,u))>0 for u in x.split(512)])


def cap(net,k,state,m,pts,pair,limit):
    """Use one multiplier for the whole chart. Validate the actual gate after scaling."""
    _,z,x,y,idx,_ = state
    change = m(z)
    r = y-x
    risk = pairs(x,r,change)
    step = fraction(r,change,limit)
    if len(risk):
        a,b = risk.T
        step = min(step,fraction(r[a]-r[b],change[a]-change[b],(x[a]-x[b]).norm(dim=1)))
    if len(idx):
        e = net.moe.experts[k]
        obs = pts[idx]
        codes = e.encoder(encode(net,obs))
        out = net.autoencoder.decode(e.decoder(codes))
        moved = m(codes)
        step = min(step,fraction(out-obs,moved,limit))
        before = membership(net,out).gather(1,pair[idx])
    norm = r.square().sum()
    for _ in range(15):
        if (r+step*change).square().sum()<=norm:
            if not len(idx) or not (before&~membership(net,out+step*moved).gather(1,pair[idx])).any():
                return step,len(risk)
        step *= .5
    return 0.,len(risk)


@torch.no_grad()
def fit(net,runs,unit,count=96):
    train,pts,pair,tie,weight = samples(net,runs)
    systems = prepare(net,train,pts,pair,count)
    # Match the derivative scale to the same radius used in the reconstruction test.
    length = .05/unit
    coefs = stable(net,systems,pts,weight,train,length)
    models = {t:layers(systems,v) for t,v in coefs.items()}
    models['safe'] = copy.deepcopy(models['secant'])
    records = []
    for tag,maps in models.items():
        for k,(m,state) in enumerate(zip(maps,systems)):
            _,z,x,y,idx,_ = state
            step,risk = 1.,0
            if tag=='safe':
                step,risk = cap(net,k,state,m,pts,pair,length)
                m.coef.mul_(step)
            delta = m(z)
            rms = lambda u:float(u.norm()*unit/math.sqrt(len(u)))
            records.append(dict(tag=tag,expert=k,n=len(x),d=z.size(1),centers=len(m.c),
                                contacts=len(idx),ties=int(tie[idx].sum()),change=rms(delta),
                                before=rms(y-x),after=rms(y+delta-x),step=step,risk=risk))
        print(tag,len(pts),int(tie.sum()),flush=True)
    return models,records


@torch.no_grad()
def run(cfg):
    if not cfg.train or cfg.sample:
        raise ValueError('Training sequences only.')
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    net,x,scale,_,ds = source(cfg)
    (_,v), = tracks(cfg,x,ds)
    maps,rows = fit(net,[q.double() for q in v],scale/math.sqrt(x.size(1)))
    torch.save(saved(net,x,maps),folder/'maps.pth')
    table(folder/'fit.csv',rows)


if __name__=='__main__':
    run(config())
