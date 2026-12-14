"""Small post-fit series for inspecting the LO shortcut and decoder extrapolation."""
import torch

from pair_eval import groups
from pair_extend import codes,support
from pair_model import arguments
from pair_pool import pool
from pair_shortcut import graph,prune,target
from pair_slope import fit
from pilot import OUT
from report import table


@torch.no_grad()
def run(cfg):
    folder = OUT/cfg.tag
    dest = folder/'trace.csv'
    if dest.exists():
        raise FileExistsError(dest)
    if cfg.name!='lo' or cfg.features!='input':
        raise ValueError('This post-fit trace uses the ordered LO test trajectory.')
    p = pool(cfg)
    adj,_ = graph((p.a@p.axes0).cpu().double().numpy(),p.degree)
    old = p.ref
    masked,_,i,j = prune(adj)
    p.ref = target(p,masked)
    if p.ref is None or len(i)!=1:
        raise ValueError('Expected one removed edge and connected support.')
    net = fit(p,cfg,'quad_slope',folder)
    limits = support(*codes(net,p.raw))
    # Choose the owner at the detected edge. No temporal indices enter training.
    k = int(p.scores[i[0]].argmax())
    a,b = sorted([int(p.order[i[0]]),int(p.order[j[0]])])
    idx = p.order.argsort()
    old,new = old[idx,k,0],p.ref[idx,k,0]
    rows = []
    for t in sorted({a,b,*range(max(0,a-2*(b-a)),b,3)}):
        rows.append(dict(part='reference',index=t,k=k,endpoint=int(t in (a,b)),
                         old=float(old[t]),new=float(new[t])))
    data,factor = groups(cfg,p)
    x = data['full'].to(p.a)
    g,z = codes(net,x)
    err = []
    for v in x.split(64):
        y,_ = net(.99*v,v.new_full((len(v),1),.99),hard=True)
        err.append((y-v).square().mean(1).sqrt()*factor)
    error = torch.cat(err)
    for t in sorted({*range(0,len(x),20),5999,7999,9999}):
        rows.append(dict(part='trajectory',index=t,k=k,owner=int(g[t].argmax()),z=float(z[t,k]),
                         lo=float(limits[0][k]),hi=float(limits[1][k]),error=float(error[t])))
    table(dest,rows)


if __name__=='__main__':
    run(arguments())
