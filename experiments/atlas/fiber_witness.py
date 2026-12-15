"""Check the same crossing witnesses before and after decoder-only updates."""
import copy
import math

import torch

from arc_search import collect
from pact_common import matched,points
from pact_members import membership
from verify import encode


EMPTY = dict(decoded_max=0.,bound_max=0.,bound_bad=0,error_max=0.,error_bad=0)


def bounds(dist,decoded,error,mask):
    """Triangle inequality for the two endpoint errors, even for inexact roots."""
    # Each row is one pair, not two independent failures or two uncovered frames.
    if not mask.any():
        return EMPTY
    lower = .5*(dist-decoded).clamp_min(0.)
    y,b,e = decoded[mask],lower[mask],error[mask]
    if not torch.isfinite(y+b+e).all() or (b>e+1.e-10).any():
        raise ArithmeticError('Invalid endpoint bound.')
    return dict(decoded_max=float(y.max()),bound_max=float(b.max()),bound_bad=int((b>.05).sum()),
                error_max=float(e.max()),error_bad=int((e>.05).sum()))


def responses(net,q,k,unit):
    if not len(k):
        return (q,k),dict(pool=0,roots=0,owned_roots=0,far_roots=0,
                          root_max_distance=0.,root_max_gap=0.),None
    s,e = membership(net,q,unit)
    active = matched(s,e,k)[0]
    owned = active&(s.argmax(1).view(-1,2)==k[:,None]).all(1)
    h = encode(net,q)
    z = torch.stack([expert.encoder(h) for expert in net.moe.experts],1)
    keys = k.repeat_interleave(2)
    codes = z[torch.arange(len(q),device=q.device),keys]
    y = torch.empty_like(q)
    for j in k.unique().tolist():
        take = keys==j
        y[take] = net.autoencoder.decode(net.moe.experts[j].decoder(codes[take]))
    dist = (q[::2]-q[1::2]).norm(dim=1)*unit
    gap = (codes[::2]-codes[1::2]).norm(dim=1)
    if not torch.isfinite(z).all() or not (dist[active]>1.e-5).all():
        raise ArithmeticError('Invalid crossing witnesses.')
    decoded = (y[::2]-y[1::2]).norm(dim=1)*unit
    error = (y-q).norm(dim=1).view(-1,2).amax(1)*unit
    row = dict(pool=len(k),roots=int(active.sum()),owned_roots=int(owned.sum()),
               far_roots=int((active&(dist>.01)).sum()),
               root_max_distance=float(dist[active].max()) if active.any() else 0.,
               root_max_gap=float(gap[active].max()) if active.any() else 0.)
    return (q,k,s,z),row,(dist,decoded,error,active,owned)


@torch.no_grad()
def witness(models,gate,x,buf,unit,orbit,parts):
    """Call after checking frozen parameters. Only the encoder search is shared."""
    if next(iter(models),None)!='base' or not math.isfinite(unit) or unit<=0 or parts<1:
        raise ValueError('Expected base first, positive scale and subdivisions.')
    search = copy.deepcopy(models['base'])
    search.moe.gate = gate
    cache,_ = collect(search,x,buf,unit,parts,.5)
    rows = {}
    for tag,net in models.items():
        # Lorenz refinement also rejects pairs with a large decoded gap.
        q,k = points(net,cache,buf,unit,orbit)
        current,row,data = responses(net,q,k,unit)
        if tag=='base':
            ref = current
        elif len(current)!=len(ref) or any(not torch.equal(a,b) for a,b in zip(current,ref)):
            raise ArithmeticError('Changed crossing points, expert IDs, logits or codes.')
        for i,prefix in enumerate(('root','owned')):
            stats = bounds(*data[:3],data[3+i]) if data else EMPTY
            row.update({prefix+'_'+key:value for key,value in stats.items()})
        rows[tag] = dict(parts=parts,**row)
    return rows
