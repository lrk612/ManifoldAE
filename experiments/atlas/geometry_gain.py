"""Independent CPU derivative replay of both refinements on the same directed switches."""
import torch

import chart_selection
from connected_fit import inputs
import curvature_step
import midplane
from pilot import OUT
from report import table
import scale_data
from scale_eval import options,tests
from scale_fit import build
from transition_gain import groups,evaluate,summary


@torch.no_grad()
def main(cfg):
    net,_,x,_,_,ds = inputs(cfg)
    parents = build(net,x,cfg.fit)
    ref = parents['base']
    paths = scale_data.training(cfg,x,tracks_only=True)
    points = torch.unique(torch.cat([v.flatten(0,1) for v in paths]),dim=0).to(x)
    models = chart_selection.prepare(cfg,parents,x)
    for fit in (midplane.compare,curvature_step.compare):
        candidates,_ = fit(ref,points)
        if candidates.pop('base') is not ref or models.keys()&candidates.keys():
            raise ValueError('Changed control or repeated candidate.')
        models.update(candidates)
    for m in models.values():
        m.cpu().double()
    d = net.moe.experts[0].decoder[0].in_features
    radius = (x.double()-x.double().mean(0)).norm().item()/len(x)**.5
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    def batches():
        for i,track in enumerate(paths):
            yield f'train{i}',track
        for fresh,seeds in [(False,[20261218,20261225]),(True,[20270218,20270225,20270314,20270321])]:
            cfg.fresh,cfg.seeds = fresh,seeds
            yield from tests(cfg,ds)
    records = []
    for name,tracks in batches():
        items = groups(ref,tracks.cpu().double())
        if items is None:
            continue
        u,src,dst,masks = items
        for tag,model in models.items():
            ans = evaluate(model,u,src,dst,d,radius)
            for part,mask in masks.items():
                row = summary(ans,mask,src,dst)
                records.append(dict(split=name,tag=tag,part=part,**row))
            print(name,tag,len(src),float(ans['full'].max()),flush=True)
    table(dest/'gain.csv',records)


if __name__=='__main__':
    main(options(spatial=True))
