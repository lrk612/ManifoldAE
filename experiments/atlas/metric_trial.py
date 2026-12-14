"""Stress tests of local residual damping with independent directed endpoint checks."""
import copy

import torch

from connected_fit import inputs
from held_pairs import check
import metric_step
from pilot import OUT
from readout_report import aggregate
from report import table
from scale_eval import options,tests,run
from scale_fit import build
from step_eval import same_cover,explicit
from step_overlap import differential
from transition_gain import groups,push
from verify import encode


def directed(model,batch,d,unit):
    x,src,dst,masks = batch
    h = encode(model,x)
    y,B = torch.empty_like(x),x.new_empty((*x.shape,d))
    for k in src.unique().tolist():
        ids = src==k
        e = model.moe.experts[k]
        z = e.encoder(h[ids])
        y[ids],B[ids] = differential(lambda v:model.autoencoder.decode(e.decoder(v)),z)
    out = x.new_empty(len(x))
    for k in dst.unique().tolist():
        for ids in torch.where(dst==k)[0].split(1024):
            _,T,E = push(model,k,y[ids])
            b = B[ids]
            norm = torch.linalg.matrix_norm
            out[ids] = norm(b-T@(E@b))/norm(b)
    if not torch.isfinite(out).all():
        raise ArithmeticError('Invalid transition.')
    error = (x-y).norm(dim=1)*unit
    end = ~masks['tie']
    # The groups function orders all left endpoints, all right endpoints,
    # then all visible ties. Each point contributes both directions.
    sides = error[end].reshape(2,-1,2).amax((0,2))
    roots = error[~end].reshape(-1,2).amax(1)
    result = dict(switches=len(sides),fail=int((sides>.05).sum()),valid=len(roots),
                  tie_fail=int((roots>.05).sum()))
    for key,mask in dict(end=end,**masks).items():
        a = out[mask]
        result[key+'_n'] = len(a)
        if len(a):
            result[key+'_peak'] = float(a.max())
            result[key+'_rms'] = float(a.square().mean().sqrt())
    return result


@torch.no_grad()
def main(cfg):
    net,_,x,scale,ts,ds = inputs(cfg)
    model = build(net,x,cfg.fit)['base']
    models = metric_step.variants(model.cpu())
    train = x.cpu()
    d = net.moe.experts[0].decoder[0].in_features
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    checks = {k:explicit(m,train[:128],ts) for k,m in models.items()}
    precise = {k:copy.deepcopy(m).double() for k,m in models.items()}
    records,charts = [],[]
    for name,tracks in tests(cfg,ds):
        points = tracks.cpu().flatten(0,1)
        unit = scale/points.size(1)**.5
        clean = same_cover(models,points[:256],ts)
        batch = groups(precise['base'],tracks.cpu().double())
        for tag,m in models.items():
            errors = []
            for p in points.split(256):
                h = encode(m,p)
                f,w = m.moe.expert_outputs(h)
                y = m.autoencoder.decode(f.flatten(0,1)).unflatten(0,w.shape)
                soft = (w[:,:,None]*y).sum(1)
                hard = y[torch.arange(len(p)),w.argmax(1)]
                errors.append(torch.stack([(u-p).square().mean(1) for u in (soft,hard)],1))
            soft,hard = (torch.cat(errors).mean(0).sqrt()*scale).tolist()
            stats = directed(precise[tag],batch,d,unit)
            # Use the original all-pairs checker in double precision.
            rows = list(check(precise[tag],train.double(),points.double()))
            admitted = sum(q['owned']>=d+1 and q['max_train']<=.05 and q['train_rho']<1. for q in rows)
            charts.extend(dict(split=name,tag=tag,**q) for q in rows)
            r = dict(split=name,tag=tag,n=len(points),K=len(rows),d=d,accepted=admitted,soft=soft,
                     hard=hard,soft_check=clean[tag],noisy_check=checks[tag],**stats,**aggregate(rows))
            records.append(r)
            print(name,tag,r['test_bad'],r['fail'],r['tie_fail'],soft,r['end_peak'],r['tie_peak'],flush=True)
    table(dest/'metrics.csv',records)
    table(dest/'charts.csv',charts)


if __name__=='__main__':
    cfg = options(spatial=True)
    if cfg.sample:
        run(cfg,lambda cfg,models,x:metric_step.variants(models['base']))
    else:
        main(cfg)
