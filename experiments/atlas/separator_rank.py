"""Prospective risk scores. Neither the direction nor the pair is fitted on later roots."""
import torch

from arc_search import collect,positions
from separator_geom import candidates,dot,gap
from spatial_fit import margins
from verify import encode


def keys(k,pair,n):
    if (pair.shape!=(len(k),2) or n<=1 or (k<0).any() or (pair<0).any()
            or (pair>=n).any() or (pair[:,0]==pair[:,1]).any()):
        raise ValueError('Invalid expert or edge index.')
    i,j = pair.long().sort(1).values.unbind(1)
    return (k.long()*n+i)*n+j


def ranks(score,group):
    """Within-stratum percentile with stable tie breaking."""
    ids = score.argsort(stable=True)
    order = ids[group[ids].argsort(stable=True)]
    _,counts = group[order].unique_consecutive(return_counts=True)
    sizes = torch.repeat_interleave(counts,counts,output_size=len(order))
    start = torch.repeat_interleave(counts.cumsum(0)-counts,counts,output_size=len(order))
    place = torch.arange(len(order),device=score.device)-start
    p = (place.double()+.5)/sizes
    return torch.zeros_like(p).scatter_(0,order,p)


def top_hits(score,positive,count,group=None):
    if (score.ndim!=1 or score.shape!=positive.shape or not torch.isfinite(score).all()
            or not 1<=count<=len(score) or positive.dtype!=torch.bool):
        raise ValueError('Invalid scores or budget.')
    q = score if group is None else ranks(score,group)
    return int(positive[q.argsort(stable=True)[:count]].sum())


def contains(source,query):
    if not len(source):
        return torch.zeros_like(query,dtype=torch.bool)
    ordered = source.sort().values
    return ordered[torch.searchsorted(ordered,query).clamp_max(len(ordered)-1)]==query


def broaden(k,pair,n):
    """Exclude roots from the neighboring time edges too, without joining tracks."""
    step = torch.arange(-1,2,device=k.device)
    delta = torch.cartesian_prod(step,step)
    p = pair[:,None,:]+delta[None]
    i,j = torch.where((p>=0).all(2)&(p<n).all(2)&(p[:,:,0]!=p[:,:,1]))
    return keys(k[i],p[i,j],n).unique()


@torch.no_grad()
def mine(net,x,packed,unit):
    """Search every expert again. Include early roots outside the active domain as exclusions."""
    cache,_ = collect(net,x,packed,unit,4,.5)
    obs,ids,data = packed
    charts,pairs,live = [],[],[]
    for k,(a,t) in enumerate(cache):
        if len(a):
            a = a.to(ids)
            p = positions(data,a,t.to(obs))
            live.append((margins(net,encode(net,p))[:,k]>0).reshape(-1,2).all(1))
            charts.append(ids.new_full((len(a),),k))
            pairs.append(ids[a])
    if not pairs:
        z = ids[:0]
        return dict(all=z,halo=z,inside=z,count=0)
    pair,k,hit = map(torch.cat,(pairs,charts,live))
    exact = keys(k,pair,len(obs))
    return dict(all=exact.unique(),halo=broaden(k,pair,len(obs)),inside=exact[hit].unique(),
                count=int(hit.sum()))


def readings(net,expert,x,h,n,d):
    # Three samples per segment, in the same chart. Direction fixed by the observed endpoints.
    def reconstruct(q):
        return net.autoencoder.decode(expert(encode(net,q))[0])
    y = net.autoencoder.decode(expert(h.flatten(0,2))[0]).view_as(x)
    w = n.repeat_interleave(2,0)
    mid = x[:,:,1].flatten(0,1)
    u = torch.func.jvp(reconstruct,(mid,),(w,))[1]
    norm = u.norm(dim=1).reshape(-1,2).mean(1)
    chord = (x[:,1,1]-x[:,0,1]).norm(dim=1)
    speed = (x[:,:,2]-x[:,:,0]).norm(dim=2).mean(1)
    strength = dot(w,u).reshape(-1,2).mean(1)
    return torch.stack([d,chord,-speed,d/speed.clamp_min(1.e-15),norm,strength,gap(y,n)/d],1)


METRICS = ('distance','middle','fast','relative','response','strength','order')


@torch.no_grad()
def predict(net,observed,packed):
    pair,k,n,d,h = candidates(net,observed)
    obs,ids,_ = packed
    results = d.new_empty((len(k),len(METRICS)))
    for chart,expert in enumerate(net.moe.experts):
        for i in torch.where(k==chart)[0].split(2048):
            if len(i):
                ab = pair[i]
                results[i] = readings(net,expert,observed[0][ab],h[ab],n[i],d[i])
    if not torch.isfinite(results).all():
        raise ValueError('Nonfinite directional scores.')
    return keys(k,ids[pair],len(obs)),k,results


def statistics(early,late,predicted,exclusion):
    forbidden = early[exclusion]
    fresh = late['inside'][~contains(forbidden,late['inside'])]
    code,k,scores = predicted
    keep = ~contains(forbidden,code)
    y = contains(fresh,code[keep])
    k,q = k[keep],scores[keep]
    count = max(1,len(y)//10)
    # Preserve expert, observed gap and local travel distance, without using any labels.
    bin_d = (10*ranks(q[:,0],k)).long()
    bin_s = (5*ranks(q[:,2],k)).long()
    group = 50*k+5*bin_d+bin_s
    rows = []
    for name,value in zip(METRICS,q.T):
        rows.append(dict(exclusion=exclusion,metric=name,early=early['count'],late=late['count'],
                         later_pairs=len(late['inside']),new=len(fresh),pool=len(code),
                         eligible=len(y),covered=int(y.sum()),budget=count,
                         hits=top_hits(value,y,count),stratified=top_hits(value,y,count,group)))
    return rows
