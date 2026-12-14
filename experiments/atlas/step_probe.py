"""Audit the corrected coordinates and the actual Soft map, including the update derivative."""
import torch

from pilot import OUT
from chart_step import variants
from connected_fit import inputs
from readout_eval import splits
from readout_probe import extremes
from report import table
from soft_tangent import tangent_terms
from step_eval import arguments
from tangent_validation import directions
from verify import encode,probabilities


@torch.no_grad()
def probe(net,x,basis):
    net = net.double().eval().requires_grad_(False)

    def forward(q):
        h = encode(net,q)
        s = net.moe.gate(h)
        yz = [e(h) for e in net.moe.experts]
        f,z = (torch.stack(col,1) for col in zip(*yz))
        y = net.autoencoder.decode(f.flatten(0,1)).unflatten(0,s.shape)
        p = probabilities(net.moe,s)
        return s,p,y,z

    values,domains = [],[]
    for u,b in zip(x.split(1536),basis.split(1536)):
        fixed,change,dy,dz = [],[],[],[]
        for v in b.unbind(2):
            (s,p,y,z),(_,dp,df,dq) = torch.func.jvp(forward,(u,),(v,))
            fixed.append((p[:,:,None]*df).sum(1)-v)
            change.append((dp[:,:,None]*y).sum(1))
            dy.append(df-v[:,None])
            dz.append(dq)
        a,g = torch.stack(fixed,1),torch.stack(change,1)
        support = s.amax(1,keepdim=True)-s<.5
        err,route,stop = (extremes(v)[1] for v in (a+g,g,a))
        if not values:
            ref = tangent_terms(net,u[:16],b[:16])
            diff = max(float((v[:16]-r).abs().max()) for v,r in zip((err,route,stop),ref))
            if diff>1.e-8:
                raise ValueError('Soft differential mismatch.')
        values.append(torch.stack([err,route,stop,(support.sum(1)>1).double()],1))
        local = extremes(torch.stack(dy,2)[support])[1]
        lo,hi = extremes(torch.stack(dz,2)[support])
        domains.append(torch.stack([local,lo,hi],1))
    data,charts = torch.cat(values),torch.cat(domains)
    if not torch.isfinite(data).all() or not torch.isfinite(charts).all():
        raise ArithmeticError('Nonfinite derivative.')
    err,route,stop,overlap = data.unbind(1)
    local,lo,hi = charts.unbind(1)
    return dict(n=len(x),directions=basis.size(-1),overlap=int(overlap.sum()),jvp_check=diff,
                soft_bad=int((err>=1).sum()),soft_max=float(err.max()),soft_p95=float(err.quantile(.95)),
                routing_max=float(route.max()),fixed_bad=int((stop>=1).sum()),
                added=int(((stop<1)&(err>=1)).sum()),removed=int(((stop>=1)&(err<1)).sum()),
                sites=len(local),domain_bad=int((local>=1).sum()),domain_max=float(local.max()),
                domain_p95=float(local.quantile(.95)),sigma_min=float(lo.min()),sigma_max=float(hi.max()),
                smallest_ratio=float((lo/hi.clamp_min(1.e-16)).min()),near_zero=int((lo<=1.e-8).sum()))


def distinct(models,reuse=True):
    """A screened model with all unit strengths equals the unscaled update."""
    cache = {}
    for k,net in models.items():
        key = tuple((getattr(e.encoder,'strength',None),getattr(e.encoder,'policy',None))
                    for e in net.moe.experts)
        yield k,net,cache.setdefault(key,k) if reuse else k


def run(cfg,builder=variants):
    folder = OUT/cfg.tag
    dest = folder/'tangent.csv'
    if dest.exists():
        raise FileExistsError(dest)
    net,_,x,_,_,ds = inputs(cfg)
    models,_ = builder(net,x)
    records = []
    for split,tracks in splits(cfg,ds):
        for mode,q,b in directions(tracks.cpu()):
            result = {}
            for tag,model,source in distinct(models,reuse=builder is variants):
                if tag==source:
                    result[tag] = probe(model,q.to(x.device),b.to(x.device))
                row = result[source]
                records.append(dict(name=cfg.name,split=split,tag=tag,basis=mode,**row))
                print(split,mode,tag,row['soft_bad'],row['domain_bad'],row['soft_max'],flush=True)
    table(dest,records)


if __name__=='__main__':
    run(arguments())
