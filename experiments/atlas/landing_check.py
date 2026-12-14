"""Check where each frozen decoder lands, including the actual visible switch locations."""
import torch

from connected_fit import inputs
from landing_study import tracks as fitted
import landing_shield
from pilot import OUT
from report import table
from scale_eval import options,tests
from scale_fit import build
from scale_policy import tie_points
from spatial_fit import margins
from verify import encode


def measure(models,x,src,dst,unit):
    """One source and destination per directed site. Measure domain AND fidelity."""
    ref = models['base']
    h = encode(ref,x)
    original = margins(ref,h)
    pair = torch.stack((src,dst),1)
    if (original.gather(1,pair)<=0).any():
        raise ValueError('Only measure actual joint support.')
    Y = {k:torch.empty_like(x) for k in models}
    for i in src.unique().tolist():
        for ids in torch.where(src==i)[0].split(512):
            for tag,model in models.items():
                f = model.moe.experts[i](h[ids])[0]
                Y[tag][ids] = model.autoencoder.decode(f)
    before = {}
    for tag,y in Y.items():
        pred = torch.cat([margins(ref,encode(ref,v)) for v in y.split(512)])
        own,other = (pred.gather(1,pair)>0).unbind(1)
        ok = (y-x).norm(dim=1)*unit<=.05
        both = own&other
        stats = dict(n=len(x))
        for key,status in [('target',other),('source',own),('joint',both),('accurate',ok),('all',both&ok)]:
            start = before.setdefault(key,status)
            stats[key+'_fail'] = int((~status).sum())
            stats[key+'_lost'] = int((start&~status).sum())
            stats[key+'_rescued'] = int((~start&status).sum())
        yield dict(tag=tag,**stats)


def locations(ref,path):
    x = path.flatten(0,1)
    m = torch.cat([margins(ref,encode(ref,t)) for t in x.split(512)])
    use = m>0
    # Construct ordered pairs only on genuinely shared observations.
    loc = torch.where(use.sum(1)>1)[0]
    active = use[loc]
    i,j,k = torch.where(active[:,:,None]&active[:,None,:])
    take = j!=k
    if take.any():
        yield 'shared',x[loc[i[take]]],j[take],k[take]
    for p,ij in tie_points(ref,[path]):
        if len(p):
            yield 'tie',p.repeat_interleave(2,0),ij.flatten(),ij.flip(1).flatten()


@torch.no_grad()
def main(cfg):
    net,_,x,scale,_,ds = inputs(cfg)
    raw = build(net,x,cfg.fit)
    old,other = cfg.weights.split(',')
    cfg.weights = old
    models,_ = fitted(cfg,raw,x)
    cfg.weights = other
    more,_ = fitted(cfg,raw,x,tags=landing_shield.TAGS)
    for key in ('events','base'):
        alt = more.pop(key)
        for k,v in models[key].state_dict().items():
            if not torch.equal(v,alt.state_dict()[k]):
                raise ValueError('The two studies used different controls.')
    models.update(more)
    for net in models.values():
        net.double()
    unit = scale/x.size(1)**.5
    result = []
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    for fresh,seeds in [(False,[20261218,20261225]),(True,[20270218,20270225,20270321,20270418,20270425])]:
        cfg.fresh,cfg.seeds = fresh,seeds
        for split,path in tests(cfg,ds):
            for part,obs,i,j in locations(models['base'],path.double()):
                r = list(measure(models,obs,i,j,unit))
                result.extend(dict(split=split,part=part,**v) for v in r)
                print(split,part,len(obs),[v['all_fail'] for v in r],flush=True)
    table(dest/'landings.csv',result)


if __name__=='__main__':
    main(options(spatial=True))
