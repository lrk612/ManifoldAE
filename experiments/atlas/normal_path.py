"""Check whether local normal derivatives predict finite excursions to held-out frames."""
import argparse
import math
from pathlib import Path

import torch

from pilot import OUT,ROOT
from compact_direct import restore as compact
from coverage_probe import checkpoint
from pair_eval import groups
from pair_extend import codes
from path_fit import pool
from report import table
from tangent_direct import data,restore


@torch.no_grad()
def segment(chain,points):
    """Closest point on the polygonal path, measured in the full observation space."""
    # Compute all segment projections using distances to endpoints.
    chain = chain.double()
    norm2 = torch.cat([b.square().sum(1) for b in chain.diff(dim=0).split(128)])
    if not (norm2>0).all():
        raise ValueError('Zero length edge in reference path.')
    rows = []
    for x in points.split(64):
        dist = torch.cdist(x.double(),chain).square()
        inner = .5*(dist[:,:-1]-dist[:,1:]+norm2)
        a = (inner/norm2).clamp(0.,1.)
        err = dist[:,:-1]+a*(a*norm2-2*inner)
        best,j = err.min(1)
        t = a.gather(1,j[:,None])[:,0]
        rows.append((dist.argmin(1),j,t,best.clamp_min(0.).sqrt()))
    return [torch.cat(r) for r in zip(*rows)]


@torch.no_grad()
def trace(net,chain,points,unit,location):
    vertex,j,t,dist = location
    truth = chain[j]+t[:,None].to(chain)*(chain[j+1]-chain[j])
    g,y = codes(net,points)
    owner = g.argmax(1,keepdim=True)
    z = codes(net,chain)[1]
    left = z[j].gather(1,owner)[:,0]
    right = z[j+1].gather(1,owner)[:,0]
    step = (left-right).abs()
    if (step<=0).any():
        raise ValueError('Collapsed edge of comparison path.')
    # Keep the same test owner throughout. Count disagreements separately.
    rows = []
    for ref,index in [('sample',vertex),('segment',j)]:
        x = chain[index] if ref=='sample' else truth
        h,start = codes(net,x)
        v = start.gather(1,owner)[:,0]
        gap = (x-points).norm(dim=1)*unit
        if ref=='segment':
            torch.testing.assert_close(gap,(dist*unit).to(gap),atol=2.e-6,rtol=2.e-5)
        for fraction in (.25,.5,.75,1.):
            end = y if fraction==1 else codes(net,x+fraction*(points-x))[1]
            change = (end.gather(1,owner)[:,0]-v).abs()/step
            rows.append(dict(anchor=ref,fraction=fraction,n=len(points),
                             owner_change=int((h.argmax(1)!=owner[:,0]).sum()),
                             index_gap=int(((vertex-j-t).abs()>8).sum()),
                             gap_median=float(gap.quantile(.5)),gap_p95=float(gap.quantile(.95)),
                             median=float(change.quantile(.5)),p95=float(change.quantile(.95)),
                             over_1=int((change>1).sum()),over_8=int((change>8).sum())))
    return rows


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    early,p = data(cfg)
    train,order = pool(p.raw.cpu(),'expand',dest)
    extra = order[order>=len(p.raw)]
    if not len(extra) or not (torch.equal(order[:len(extra)],extra) or torch.equal(order[-len(extra):],extra)):
        raise ValueError('Expected a single accepted end.')
    chain = train[extra].to(p.a)
    seq,factor = groups(cfg,p)
    x = seq['test'].to(p.a)
    where = segment(chain,x)
    rows = []
    for tag in cfg.models:
        folder = OUT/tag
        if (folder/'compact.pth').is_file():
            state = checkpoint(folder/'compact.pth')
            net = compact(early,state)
        else:
            state = checkpoint(folder/'model.pth')
            net = restore(early,state)
        if state['name']!='lo' or state['n']!=len(train):
            raise ValueError('Unmatched training set.')
        net.to(x.device).double()
        batch = trace(net,chain.double(),x.double(),factor/math.sqrt(x.size(1)),where)
        rows.extend(dict(tag=tag,seed=state['seed'],**r) for r in batch)
        print(tag,*[(r['anchor'],r['median'],r['over_8']) for r in batch if r['fraction']==1],flush=True)
    table(dest/'path.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('models',nargs='+')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    p.set_defaults(name='lo')
    torch.set_num_threads(1)
    run(p.parse_args())
