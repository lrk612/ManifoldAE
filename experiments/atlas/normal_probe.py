"""Local response of a scalar chart to held-out points near a fitted training path."""
import argparse
import math
from pathlib import Path

import torch

from pair_eval import groups
from pair_extend import aligned,codes
from pair_pool import pool
from pair_shortcut import graph,prune,target
from pair_slope import fit
from path_fit import pool as augment
from pilot import OUT,ROOT
from report import table
from verify import encode


@torch.enable_grad()
def chart_gradient(net,x,k):
    """Differentiate the selected scalar chart at each anchor, holding the owner fixed."""
    x = x.detach().requires_grad_(True)
    h = encode(net,x)
    z = torch.cat([e.encoder(h) for e in net.moe.experts],1)
    if z.size(1)!=len(net.moe.experts):
        raise ValueError('Expected scalar charts.')
    return torch.autograd.grad(z.gather(1,k[:,None]).sum(),x)[0]


def summarize(values):
    row = {}
    for name,value in values.items():
        finite = value[torch.isfinite(value)]
        q = torch.tensor([.5,.95],device=value.device,dtype=value.dtype)
        median,high = finite.quantile(q).tolist() if len(finite) else (None,None)
        row[name+'_median'],row[name+'_p95'] = median,high
    return row


@torch.no_grad()
def measure(net,extra,test,unit,*,location=None):
    """One row per test point before aggregation. extra is one ordered open chain.

    unit converts input L2 to normalized observation distance. Gradients are taken
    in the test point's Top1 chart. By default use the nearest vertex and mean
    incident steps. For normal_path.segment locations use the projected point
    and the containing edge. In that case distinct counts edges, ends counts
    projections onto an endpoint of the entire chain.
    """
    if extra.ndim!=2 or len(extra)<2 or test.ndim!=2 or not len(test) or test.size(1)!=extra.size(1):
        raise ValueError('Expected a chain and test points of the same dimension.')
    if not math.isfinite(unit) or unit<=0:
        raise ValueError('Expected a positive observation scale.')
    logits,z = codes(net,extra)
    g,y = codes(net,test)
    owner = g.argmax(1)
    chain = extra.double()
    # Resolve nearby turns in the original observation space, before PCA.
    if location is None:
        nearest = torch.cat([torch.cdist(b.double(),chain).argmin(1) for b in test.split(64)])
        ends = (nearest==0)|(nearest==len(chain)-1)
    else:
        _,nearest,fraction,_ = location
        ends = ((nearest==0)&(fraction==0))|((nearest==len(chain)-2)&(fraction==1))
    rows,changes = [],[]
    for ids in torch.arange(len(test),device=test.device).split(64):
        j,k = nearest[ids],owner[ids]
        if location is None:
            lo,hi = (j-1).clamp_min(0),(j+1).clamp_max(len(chain)-1)
            anchor = extra[j]
            label,z0 = logits[j].argmax(1),z[j,k].double()
            step = ((chain[hi]-chain[j]).norm(dim=1)+(chain[j]-chain[lo]).norm(dim=1))/(hi-lo)
            zstep = ((z[hi,k]-z0).abs()+(z0-z[lo,k]).abs())/(hi-lo)
        else:
            lo,hi = j,j+1
            anchor = extra[lo]+fraction[ids,None].to(extra)*(extra[hi]-extra[lo])
            scores,v = codes(net,anchor)
            label,z0 = scores.argmax(1),v.gather(1,k[:,None])[:,0].double()
            step = (chain[hi]-chain[lo]).norm(dim=1)
            zstep = (z[hi,k].double()-z[lo,k].double()).abs()
        changes.append(label!=k)
        tangent = chain[hi]-chain[lo]
        if (tangent.norm(dim=1)==0).any():
            raise ValueError('Undefined chord direction.')
        tangent = torch.nn.functional.normalize(tangent,dim=1)
        grad = chart_gradient(net,anchor,k).double()
        along = (grad*tangent).sum(1)
        normal = grad-along[:,None]*tangent
        delta = test[ids].double()-anchor.double()
        offset = (delta*tangent).sum(1)
        transverse = delta-offset[:,None]*tangent
        dz = y[ids,k].double()-z0
        a,b = along*offset,(normal*transverse).sum(1)
        rows.append(torch.stack([delta.norm(dim=1)*unit,step*unit,transverse.norm(dim=1)*unit,
                                 dz.abs(),zstep,along.abs()/unit,normal.norm(dim=1)/unit,
                                 a.abs(),b.abs(),(dz-a-b).abs()],1))
    values = torch.cat(rows)
    if not torch.isfinite(values).all():
        raise ValueError('Nonfinite coordinates or derivatives.')
    xgap,xstep,perp,zgap,zstep,t,n,a,b,error = values.T
    stats = summarize(dict(xgap=xgap,xstep=xstep,xgap_steps=xgap/xstep,perp_steps=perp/xstep,
                           zgap=zgap,zstep=zstep,zgap_steps=zgap/zstep,tangent=t,normal=n,
                           ratio=n/t,linear_t_steps=a/zstep,linear_n_steps=b/zstep,
                           remainder_steps=error/zstep))
    return dict(n=len(test),extra=len(extra),distinct=len(nearest.unique()),
                ends=int(ends.sum()),changed=int(torch.cat(changes).sum()),
                zero_t=int((t==0).sum()),zero_step=int((zstep==0).sum()),**stats)


@torch.no_grad()
def run(cfg):
    folder = OUT/cfg.tag
    folder.mkdir(parents=True,exist_ok=False)
    prefix = 'pairO' if cfg.seed==1 else 'repeatO'
    weights = OUT/prefix/f'lo_input{cfg.seed}'
    p = pool(cfg)
    adj,_ = graph((p.a@p.axes0).cpu().double().numpy(),p.degree)
    p.ref = target(p,prune(adj)[0])
    if p.ref is None:
        raise ValueError('Could not reproduce the filtered chart.')
    train,ids = augment(p.raw.cpu(),'expand',folder)
    if ids is None or len(train)==len(p.raw):
        raise ValueError('No accepted extension.')
    index = ids[ids>=len(p.raw)]
    if not ((ids[:len(index)]==index).all() or (ids[-len(index):]==index).all()):
        raise ValueError('Expected a single accepted end.')
    expanded = aligned(p,train,ids)
    extra = train[index].to(p.raw)
    data,factor = groups(cfg,p)
    test = data['test'].to(p.raw)
    rows = []
    for mode,source in [('native',p),('joint',expanded)]:
        net = fit(source,cfg,'quad_slope',weights)
        stats = measure(net,extra,test,factor/math.sqrt(test.size(1)))
        rows.append(dict(seed=cfg.seed,mode=mode,**stats))
    table(folder/'normal.csv',rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--source',type=Path,default=ROOT)
    parser.add_argument('--seed',type=int,choices=(1,2,3),default=1)
    parser.add_argument('--device',default='cuda')
    parser.set_defaults(name='lo',features='input')
    torch.set_num_threads(1)
    run(parser.parse_args())
