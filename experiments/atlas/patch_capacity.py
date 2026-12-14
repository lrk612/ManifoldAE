"""Best per-root worst error if chart owners may be selected independently."""
import argparse
import math

import torch

from arc_search import options,pack,positions,tracks
from connected_fit import inputs
from pilot import OUT
from readout_eval import splits
from receiver_fit import load_receivers
from receiver_sites import archive
from report import table
from scale_fit import build
from segment_mine import load
from segment_select import load as selected
from verify import encode
from weld_fit import bank,restore


def floor(error,labels):
    """At least one side must leave the colliding chart. No routing or continuity cost."""
    if (error.ndim!=3 or error.shape[1]!=2 or error.size(2)<2 or
            labels.shape!=(len(error),) or not torch.isfinite(error).all() or
            (error<0).any() or (labels<0).any() or (labels>=error.size(2)).any()):
        raise ValueError('Expected finite nonnegative errors for each end of a crossing.')
    best = error.amin(2)
    other = error.scatter(2,labels[:,None,None].expand(-1,2,1),torch.inf).amin(2)
    return best.amax(1),torch.maximum(other,best.flip(1)).amin(1)


def evaluate(models,cache,unit):
    sites = [(k,v.view(-1,2,v.size(-1))) for k,v in enumerate(cache) if len(v)]
    p = torch.cat([v for k,v in sites])
    labels = torch.cat([torch.full((len(v),),k,device=p.device,dtype=torch.long) for k,v in sites])
    items = {tag:[] for tag in models}
    base = models['base']
    for x in p.flatten(0,1).split(1024):
        h = encode(base,x)
        codes = [e.encoder(h) for e in base.moe.experts]
        for tag,m in models.items():
            if not torch.equal(h,encode(m,x)):
                raise ValueError('Changed shared features.')
            errors = []
            for z,e in zip(codes,m.moe.experts):
                if not torch.equal(z,e.encoder(h)):
                    raise ValueError('Changed chart coordinates.')
                y = m.autoencoder.decode(e.decoder(z))
                errors.append((y-x).norm(dim=1)*unit)
            items[tag].append(torch.stack(errors,1))
    for tag,chunks in items.items():
        best,paired = floor(torch.cat(chunks).unflatten(0,(-1,2)),labels)
        no = best>.05
        bad = paired>.05
        if tag=='base':
            ref = bad
        yield dict(tag=tag,roots=len(p),uncovered=int(no.sum()),forced=int((bad&~no).sum()),
                   bad=int(bad.sum()),lost=int((bad&~ref).sum()),rescued=int((ref&~bad).sum()),
                   point_max=float(best.max()),pair_max=float(paired.max()),
                   pair_p95=float(paired.quantile(.95)))


@torch.no_grad()
def run(cfg):
    if cfg.sample:
        raise ValueError('Expected a crossing cache.')
    raw,_,x,scale,_,ds = inputs(cfg)
    base = build(raw,x,cfg.fit)['base'].double().eval()
    net = selected(base,x,cfg.routes,cfg.calib)['normal']
    models = load_receivers(base,x,cfg.receivers)
    before = restore(net,x,cfg.initial)
    new = restore(net,x,cfg.maps)
    decoders = bank(net,dict(secant=before['secant'],jet=new['jet'],protected=new['protected']))
    for tag in ('secant','jet','protected'):
        models[tag] = decoders[tag]
    unit = scale/math.sqrt(x.size(1))
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=False,parents=True)
    data = []
    if cfg.train:
        (_,v), = tracks(cfg,x,ds)
        packed,wide = archive(base,v,cfg.search,'train')
        cache = [positions(packed[2],pair,t) for pair,t in wide]
        data.extend(dict(split='train',**r) for r in evaluate(models,cache,unit))
    else:
        for split,v in splits(cfg,ds):
            root = cfg.fresh_roots if split in ('20270905','20270912') else cfg.roots
            cache = load(root,base,pack([v.double()]),split)
            records = list(evaluate(models,[q.to(x.device) for q in cache],unit))
            data.extend(dict(split=split,**r) for r in records)
            print(split,[(r['tag'],r['bad']) for r in records],flush=True)
    table(folder/'floor.csv',data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('routes','calib','receivers','initial','maps','search','roots','fresh-roots'):
        p.add_argument('--'+name,required=True)
    run(options(p))
