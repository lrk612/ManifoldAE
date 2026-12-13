"""Check Soft derivatives after changing the selected expert domains."""
import argparse
from pathlib import Path

import torch

from pilot import OUT,ROOT
from connected_fit import inputs
from cycle_metric import tail_cost,variants
from readout_eval import splits
from readout_probe import extremes
from report import rows,table
from soft_tangent import tangent_terms
from tangent_validation import directions
from verify import encode


@torch.no_grad()
def measure(models,x,b):
    # Reuse the same branch decodes and re-encodings for all clean gate variants.
    net = models['base']
    keys = list(models)
    metric = models['logcost' if 'logcost' in models else 'metric'].moe.gate
    def forward(q):
        h = encode(net,q)
        f,p = net.moe.expert_outputs(h)
        y = net.autoencoder.decode(f.flatten(0,1)).unflatten(0,p.shape)
        dh = (h[:,None]-encode(net,y.flatten(0,1)).unflatten(0,p.shape))/metric.scale
        cost = (dh@metric.transform).square().sum(-1)/.0125**2
        prior = (p+.05/p.shape[1]).log()
        w = []
        for tag in keys:
            if tag=='base':
                w.append(p)
            elif tag=='bounded':
                w.append((prior-dh.square().sum(-1)/.0125**2).softmax(1))
            elif tag=='metric':
                w.append((prior-cost).softmax(1))
            elif tag in ('logcost','capcost'):
                w.append((prior-tail_cost(cost,tag)).softmax(1))
            else:
                cut = models[tag].moe.gate.cut
                w.append((prior-torch.relu((cost+1.e-12).sqrt()-cut).square()).softmax(1))
        return torch.stack(w),y

    logs = []
    for n,(u,v) in enumerate(zip(x.split(512),b.split(512))):
        total,fixed,route = [],[],[]
        for vec in v.unbind(2):
            (w,y),(dw,dy) = torch.func.jvp(forward,(u,),(vec,))
            f = torch.einsum('mij,ijk->mik',w,dy)
            r = torch.einsum('mij,ijk->mik',dw,y)
            total.append(f+r)
            fixed.append(f-vec)
            route.append(r)
        out = torch.stack(total,2)
        lo,hi = extremes(out.flatten(0,1))
        err = extremes((out-v.transpose(1,2)).flatten(0,1))[1]
        stop,part = [extremes(torch.stack(z,2).flatten(0,1))[1] for z in (fixed,route)]
        overlap = (w>torch.exp(w.new_tensor(-.5))*w.amax(2,keepdim=True)).sum(2)>1
        values = torch.stack((err,part,stop,lo,hi,overlap.flatten().double()),1).view(len(keys),len(u),6)
        if n==0:
            checks = []
            for i,tag in enumerate(keys):
                truth = tangent_terms(models[tag],u[:32],v[:32])
                delta = float((values[i,:32,:3]-torch.stack(truth[:3],1)).abs().max())
                if delta>1.e-8:
                    raise ArithmeticError(f'Derivative check failed for {tag}.')
                checks.append(delta)
        logs.append(values)
    result = torch.cat(logs,1)
    if not torch.isfinite(result).all():
        raise ArithmeticError('Nonfinite derivative.')
    for i,tag in enumerate(keys):
        total,route,fixed,lo,hi,overlap = result[i].unbind(1)
        yield dict(tag=tag,n=len(x),overlap=int(overlap.sum()),jvp_check=checks[i],
                   soft_bad=int((total>=1).sum()),branch_bad=int((fixed>=1).sum()),
                   added=int(((total>=1)&(fixed<1)).sum()),removed=int(((total<1)&(fixed>=1)).sum()),
                   overlap_bad=int(((total>=1)&overlap.bool()).sum()),soft_max=float(total.max()),
                   soft_p95=float(total.quantile(.95)),routing_max=float(route.max()),
                   branch_max=float(fixed.max()),sigma_min=float(lo.min()),sigma_max=float(hi.max()),
                   near_zero=int((lo<1.e-6).sum()))


def run(cfg):
    folder = OUT/cfg.tag
    dest = folder/'routing.csv'
    if dest.exists():
        raise FileExistsError(dest)
    ref,_,x,_,_,ds = inputs(cfg)
    models = variants(ref,x,cfg.tails)
    if not cfg.tails:
        chosen, = (r for r in rows(folder/'selection.csv') if r['selected']=='1')
        if chosen['cut']!='base':
            import copy
            models['guarded'] = copy.deepcopy(models['margin'])
            models['guarded'].moe.gate.cut = float(chosen['cut'])
    for model in models.values():
        model.double().requires_grad_(False).eval()
    entries = []
    for split,tracks in splits(cfg,ds):
        for basis,q,b in directions(tracks.cpu()):
            group = list(measure(models,q.to(x.device),b.to(x.device)))
            print(split,basis,[(r['tag'],r['soft_bad']) for r in group],flush=True)
            entries.extend(dict(name=cfg.name,K=ref.moe.n_experts,split=split,basis=basis,
                                excluded=tracks.size(0)*tracks.size(1)-len(q),**r) for r in group)
    table(dest,entries)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('ks','lorenz'))
    p.add_argument('tag')
    p.add_argument('start')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--seeds',type=int,nargs='+',default=[20261219,20261220,20261221])
    p.add_argument('--device',default='cuda')
    p.add_argument('--tails',action='store_true')
    torch.set_num_threads(1)
    run(p.parse_args())
