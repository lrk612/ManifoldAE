"""Independent all-pair training replay and directed changes of domain on unseen observations."""
import torch

import scale_data
from connected_fit import inputs
from pilot import OUT
from report import table
from scale_eval import options,tests
from scale_fit import build
from scale_policy import tie_points
from spatial_fit import margins,prepare
from step_overlap import overlap
from verify import encode


def counts(x,r,variants):
    """Compare actual decoded residuals. No polynomial constraint or vertex screening."""
    names = list(variants)
    count = torch.zeros((len(names),4),dtype=torch.long,device=x.device)
    for a in range(0,len(x),256):
        def dist(t):
            return torch.cdist(t[a:a+256],t[a:],compute_mode='donot_use_mm_for_euclid_dist')
        dx = dist(x)
        use = torch.triu(dx>1.e-12,diagonal=1)
        before = dist(r)>=dx
        for j,tag in enumerate(names):
            after = dist(variants[tag])>=dx
            count[j] += torch.stack([use.sum(),(use&before).sum(),(use&after).sum(),(use&after&~before).sum()])
    return dict(zip(names,count.tolist()))


def outputs(models,k,h):
    for tag,m in models.items():
        yield tag,torch.cat([m.autoencoder.decode(m.moe.experts[k](v)[0]) for v in h.split(512)])


def training(models,tracks,x):
    ref = models['base']
    radius = (x.double()-x.double().mean(0)).norm()/len(x)**.5
    parts = list(tie_points(ref,tracks))
    points = torch.unique(torch.cat([v.flatten(0,1) for v in tracks]).double(),dim=0)
    h = torch.cat([encode(ref,u) for u in points.split(512)])
    mask = margins(ref,h)>0
    for k in range(ref.moe.n_experts):
        edge = torch.cat([p[(ij==k).any(1)] for p,ij in parts]) if parts else points[:0]
        u = torch.cat((points[mask[:,k]],edge))
        v = torch.cat((h[mask[:,k]],encode(ref,edge))) if len(edge) else h[mask[:,k]]
        res = {name:y-u for name,y in outputs(models,k,v)}
        base = res.pop('base')
        old = base.norm(dim=1)>.05*radius
        totals = counts(u,base,res)
        print(k,len(u),[v[-1] for v in totals.values()],flush=True)
        for tag,r in res.items():
            bad = r.norm(dim=1)>.05*radius
            pairs,a,b,added = totals[tag]
            yield dict(expert=k,tag=tag,sites=len(u),ties=len(edge),old_errors=int(old.sum()),
                       errors=int(bad.sum()),added_errors=int((bad&~old).sum()),
                       pairs=pairs,old_bad=a,bad=b,added_bad=added)


def directed(models,x,*,scan=True):
    """Align source and target IDs before counting losses, rescues and remaining failures."""
    ref = models['base']
    h = torch.cat([encode(ref,u) for u in x.split(512)])
    use = margins(ref,h)>0
    masks = {tag:[] for tag in models}
    grid = []
    for k in range(ref.moe.n_experts):
        idx = use[:,k]&(use.sum(1)>1)
        if not idx.any():
            continue
        targets = use[idx].clone()
        targets[:,k] = False
        y = dict(outputs(models,k,h[idx]))
        def inside(t):
            pred = torch.cat([margins(ref,encode(ref,u)) for u in t.split(512)])
            return pred[targets]>0
        for tag,v in y.items():
            masks[tag].append(inside(v))
        if not scan:
            continue
        # This probe has access to held-out observations. Never use it to choose a step.
        a,b = y['base'],y['noise_cov']
        seen = masks['base'][-1]|masks['noise_cov'][-1]
        for j in range(1,16):
            seen |= inside(a+(j/16)*(b-a))
        grid.append(seen)
    if not masks['base']:
        raise ValueError('No overlapping domains.')
    start = torch.cat(masks['base'])
    extra = dict(missed_grid=int((~torch.cat(grid)).sum())) if scan else {}
    for tag,model in models.items():
        actual = torch.cat(masks[tag])
        stats = overlap(model,x)
        if stats['ordered_pairs']!=len(start) or stats['outside']!=int((~actual).sum()):
            raise ValueError('Changed overlap ordering or support.')
        yield dict(tag=tag,lost=int((start&~actual).sum()),rescued=int((~start&actual).sum()),
                   **extra,**stats)


@torch.no_grad()
def main(cfg,builder=prepare,*,scan=True):
    net,_,x,_,_,ds = inputs(cfg)
    models = builder(cfg,build(net,x,cfg.fit),x)
    for net in models.values():
        net.double()
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    if cfg.fresh:
        rows = []
        for fresh in (False,True):
            if cfg.name=='lorenz' and not fresh:
                continue
            cfg.fresh = fresh
            for split,tracks in tests(cfg,ds):
                group = list(directed(models,tracks.flatten(0,1).double(),scan=scan))
                rows.extend(dict(split=split,**r) for r in group)
                print(split,[r['outside'] for r in group],flush=True)
        table(dest/'overlap.csv',rows)
    else:
        tracks = [v.to(x) for v in scale_data.training(cfg,x,tracks_only=True)]
        table(dest/'audit.csv',list(training(models,tracks,x)))


if __name__=='__main__':
    main(options(spatial=True))
