"""Where does the fixed-chart secant update break passing training pairs?"""
import argparse
import copy

import torch

from arc_search import pack,tracks
from jet_detect import positions
from jet_paths import stencil
from landing_fit import pairs
from pilot import OUT
from report import table
from segment_mine import load
from spatial_fit import margins
from verify import encode
from weld_fit import config,restore,source


def retained(net,k,ids,coeff,entry):
    """Only original cached roots are tracked. New entries into the gate are not mined."""
    ij,t = entry
    ij,t = ij.to(ids),t.to(coeff)
    if not len(ij):
        return ij
    obs = positions(coeff,ij,t)
    h = torch.cat([encode(net,u) for u in obs.split(512)])
    z = net.moe.experts[k].encoder(h)
    if not ((z[::2]-z[1::2]).norm(dim=1)<1.e-8).all():
        raise ValueError('Cached crossing no longer agrees in code space.')
    inside = torch.cat([margins(net,v)[:,k]>0 for v in h.split(512)])
    return ids[ij[inside.view(-1,2).all(1)]]


def events(use,owner,k,ids,roots):
    """Mark in-domain frames and opposite-edge frame pairs at the retained crossings."""
    take = use[:,k]
    def ends(left):
        mask = torch.zeros_like(take)
        mask[left] = True
        mask[left+1] = True
        return mask[take]
    a,b = owner[ids],owner[ids+1]
    switch = ids[(a!=b)&((a==k)|(b==k))]
    flags = dict(shared=use[take].sum(1)>1,switch=ends(switch),root=ends(roots.flatten()))
    # Each crossing contributes up to four unordered pairs. Deduplicate across roots.
    inc = torch.arange(2,device=ids.device)
    i,j = (roots[:,:,None]+inc).unbind(1)
    i,j = torch.broadcast_tensors(i[:,:,None],j[:,None,:])
    keep = take[i]&take[j]&(i!=j)
    index = take.long().cumsum(0)-1
    opposite = torch.stack((index[i[keep]],index[j[keep]]),1).sort(1).values
    return flags,torch.unique(opposite,dim=0)


def audit(x,r,delta,flags,opposite):
    """The reference population is every strictly passing nonduplicate pair."""
    n = len(x)
    if not n or not all(u.shape==x.shape and torch.isfinite(u).all() for u in (x,r,delta)):
        raise ValueError('Expected finite chart samples, residuals and changes.')
    lost = pairs(x,r,delta)
    i,j = lost.T
    degree = torch.bincount(lost.flatten(),minlength=n)
    # Stable sorting breaks degree ties by the original frame order in the chart.
    top = degree.argsort(descending=True,stable=True)[:(n+99)//100]
    hot = torch.zeros_like(degree,dtype=torch.bool)
    hot[top] = True
    out = dict(n=n,lost=len(lost),affected=int((degree>0).sum()),top_n=len(top),
               top_lost=int((hot[i]|hot[j]).sum()))
    for key,f in flags.items():
        out[key+'_n'] = int(f.sum())
        out[key+'_lost'] = int((f[i]|f[j]).sum())
    a,b = opposite.T
    out['opposite_lost'] = int(torch.isin(a*n+b,i*n+j).sum())
    counts = degree.new_zeros(2+len(flags))
    size = min(512,max(1,2**22//n))
    for p in range(0,n,size):
        def dist(v):
            return torch.cdist(v[p:p+size],v[p:],compute_mode='donot_use_mm_for_euclid_dist')
        dx = dist(x)
        ok = torch.triu((dx>1.e-12)&(dist(r)<dx),diagonal=1)
        counts[0] += ok.sum()
        hit = (a>=p)&(a<p+size)
        counts[1] += ok[a[hit]-p,b[hit]-p].sum()
        for u,f in enumerate(flags.values(),2):
            counts[u] += (ok&(f[p:p+size,None]|f[None,p:])).sum()
    out['eligible'],out['opposite_eligible'],*totals = counts.tolist()
    out.update({key+'_eligible':v for key,v in zip(flags,totals)})
    return out


@torch.no_grad()
def run(cfg):
    if not cfg.train or cfg.sample:
        raise ValueError('Training coordinates only.')
    net,x,_,_,ds = source(cfg)
    maps = restore(net,x,cfg.maps)['secant']
    (_,runs), = tracks(cfg,x,ds)
    packed = pack([v.double() for v in runs])
    train,ids,_ = packed
    # Transport.ref stores the original gate used when mining the training roots.
    original = copy.deepcopy(net)
    original.moe.gate = original.moe.gate.ref
    cache = load(cfg.mined,original,packed,'train')
    if len(maps)!=len(cache):
        raise ValueError('Mismatched chart count.')
    coeff = stencil(train,ids,5)
    h = torch.cat([encode(net,u) for u in train.split(1024)])
    raw = torch.cat([net.moe.gate(v) for v in h.split(512)])
    use = raw.amax(1,keepdim=True)-raw<.5
    rows = []
    for k,e in enumerate(net.moe.experts):
        take = use[:,k]
        u,z = train[take],e.encoder(h[take])
        y = torch.cat([net.autoencoder.decode(e.decoder(v)) for v in z.split(1024)])
        roots = retained(net,k,ids,coeff,cache[k])
        flags,opposite = events(use,raw.argmax(1),k,ids,roots)
        out = audit(u,y-u,maps[k](z),flags,opposite)
        rows.append(dict(expert=k,roots=len(cache[k][0]),retained=len(roots),**out))
    folder = OUT/cfg.tag
    folder.mkdir(parents=True,exist_ok=False)
    table(folder/'risk.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--maps',required=True)
    p.add_argument('--mined',required=True)
    run(config(p))
