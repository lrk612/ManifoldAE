"""Check collisions again after changing both the receiving inverse and the gate."""
import argparse
import math
import torch

from arc_access import alternatives
from arc_limits import bounds,connectivity
from arc_search import positions,tracks
from pilot import OUT
from receiver_eval import config,setup
from receiver_sites import archive,restore
from report import table
from verify import encode


def count_roots(bank,k,p,unit):
    """All roots were mined for the frozen coordinates, before any change of scores."""
    if not len(p):
        return
    base = bank['base']
    h = encode(base,p)
    z = base.moe.experts[k].encoder(h)
    first = base.moe.gate(h)
    original = (first.amax(1)-first[:,k]<.5).reshape(-1,2).all(1)
    top = (first.argmax(1)==k).reshape(-1,2).all(1)
    before = original[:0]
    for tag,net in bank.items():
        inside,owned = [],[]
        for feature in h.split(1024):
            s = net.moe.gate(feature)
            inside.append((s.amax(1)-s[:,k]<.5).reshape(-1,2).all(1))
            owned.append((s.argmax(1)==k).reshape(-1,2).all(1))
        active = torch.cat(inside)
        now = torch.cat(owned)
        if not torch.equal(net.moe.experts[k].encoder(h),z):
            raise ValueError('Cannot reuse crossing cache for changed coordinates.')
        use = original|active
        if not use.any():
            continue
        q = p.view(-1,2,p.size(1))[use]
        prev,keep = original[use],active[use]
        scores,error = alternatives(net,q,unit)
        prior = first.view(-1,2,first.size(1))[use]
        delta = scores-prior
        if not (delta.amax(2)-delta.amin(2)<=8.+1.e-8).all():
            raise ValueError('Search buffer insufficient.')
        cost,fit = bounds(prior,error,k)
        good = (error.gather(2,scores.argmax(2,keepdim=True)).squeeze(2)<=.05).all(1)
        if tag=='base':
            before = torch.isinf(fit[prev])
        missing = torch.isinf(fit[prev])
        removed = prev&~keep
        if (removed&(cost>8.+1.e-8)).any() or (removed&good&(fit>8.+1.e-8)).any():
            raise ArithmeticError('Impossible transfer under the score budget.')
        def n(flag):
            return int(flag.sum())
        yield dict(tag=tag,expert=k,sites=len(p)//2,n=n(original),top=n(top),inside=n(active),
                   owned=n(now),removed=n(removed),added=n(~prev&keep),top_added=n(now&~top),
                   top_removed=n(top&~now),both=n(removed&good),inaccurate=n(keep&~good),
                   live_never=n(keep&torch.isinf(fit)),never=n(missing),
                   learned=n(before&~missing),lost=n(~before&missing),
                   resolved=n(before&removed[prev]&good[prev]),
                   **{f'locked_{b}':n(cost[prev]>b) for b in (2,4,8,16)},
                   **{f'unfit_{b}':n(fit[prev]>b) for b in (2,4,8,16)})


def measure(cfg,folder,bank,x,scale,ds):
    unit = scale/math.sqrt(x.size(1))
    rows,components = [],[]
    for split,v in tracks(cfg,x,ds):
        packed,cache = archive(bank['base'],v,cfg.search,split)
        if cfg.train:
            pts = [positions(packed[2],a,t) for a,t in cache]
        else:
            pts = restore(bank['base'],v,cfg.sites,split)
        values = [dict(split=split,**r) for k,p in enumerate(pts)
                  for r in count_roots(bank,k,p,unit)]
        rows.extend(values)
        for tag in bank:
            print(split,tag,*[sum(r[q] for r in values if r['tag']==tag) for q in
                  ('n','never','resolved','removed','added','inside','owned')],flush=True)
        if not cfg.train:
            components.extend(dict(split=split,**r) for r in connectivity(bank,packed))
    if rows:
        table(folder/'roots.csv',rows)
    else:
        # A completed empty audit is distinct from a missing output file.
        from receiver_report import FIELDS
        header = ','.join(['split','tag','expert','sites',*FIELDS])
        (folder/'roots.csv').write_text(header+'\n',encoding='utf8')
    if components:
        table(folder/'components.csv',components)


@torch.no_grad()
def run(cfg):
    folder,bank,x,scale,_,ds = setup(cfg)
    measure(cfg,folder,bank,x,scale,ds)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--search',required=True)
    p.add_argument('--sites')
    run(config(p))
