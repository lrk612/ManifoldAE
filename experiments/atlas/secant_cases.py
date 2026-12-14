"""Resolve failed residual secants into compression and loss of directional alignment."""
import torch
from connected_fit import inputs
from matched_projection import wrap
from bounded_study import trajectories
from pilot import OUT
from report import table
from scale_eval import options,tests
from scale_fit import build
from spatial_fit import margins
from verify import encode


def secants(x,decoded,block=192):
    """Measure actual chord lengths. A failed sufficient test does not imply a collision."""
    tags = list(decoded)
    # pairs, violations, new, nonpositive inner product, below one tenth,
    # unresolved under any half-Lipschitz displacement, zero output, and worst deficit.
    counts = x.new_zeros(len(tags),7)
    deficit = x.new_zeros(len(tags))
    for a in range(0,len(x),block):
        def dist(v):
            return torch.cdist(v[a:a+block],v[a:],compute_mode='donot_use_mm_for_euclid_dist')
        dx = dist(x)
        active = torch.triu(dx>1.e-12,diagonal=1)
        old = dist(decoded['base']-x)>=dx
        for k,tag in enumerate(tags):
            y = decoded[tag]
            dr,dy = dist(y-x),dist(y)
            bad = active&(dr>=dx)
            # Recompute the sign by direct vector products on failed pairs.
            i,j = torch.where(bad)
            i,j = i+a,j+a
            dot = ((x[i]-x[j])*(y[i]-y[j])).sum(1)
            counts[k] += torch.stack((active.sum(),bad.sum(),(bad&~old).sum(),(dot<=0).sum(),
                                      (bad&(dy<.1*dx)).sum(),(bad&(dr-.5*dy>=dx)).sum(),
                                      (active&(dy<=1.e-10*dx)).sum()))
            deficit[k] = torch.maximum(deficit[k],((dr-.5*dy)/dx.clamp_min(1.e-12))
                                       .masked_fill(~bad,0.).amax())
    for tag,q,gap in zip(tags,counts.tolist(),deficit.tolist()):
        yield dict(tag=tag,**dict(zip(('pairs','bad','added','nonpositive','compressed',
                                     'obstructed','collapsed'),map(int,q))),worst=gap)


@torch.no_grad()
def main(cfg):
    net,_,train,_,_,ds = inputs(cfg)
    fitted,_ = trajectories(cfg,build(net,train,cfg.fit),train)
    models = {tag:fitted[tag] for tag in ('base','field','margin')}
    models.update(second=wrap(models['base']),matched=wrap(models['field']),aligned=wrap(models['margin']))
    for net in models.values():
        net.double()
    ref = models['base']
    out = OUT/cfg.tag
    out.mkdir(exist_ok=False,parents=True)
    records = []
    for fresh,seeds in [(False,[20261218,20261225]),(True,[20270218,20270225])]:
        cfg.fresh,cfg.seeds = fresh,seeds
        for split,tracks in tests(cfg,ds):
            x = tracks.flatten(0,1).double()
            h = torch.cat([encode(ref,v) for v in x.split(512)])
            use = margins(ref,h)>0
            for k in range(ref.moe.n_experts):
                mask = use[:,k]
                y = {}
                for tag,m in models.items():
                    if not mask.any():
                        y[tag] = x[:0]
                        continue
                    features = torch.cat([m.moe.experts[k](v)[0] for v in h[mask].split(512)])
                    y[tag] = m.autoencoder.decode(features)
                    if not torch.isfinite(y[tag]).all():
                        raise ArithmeticError('Nonfinite chart on test points.')
                for r in secants(x[mask],y):
                    records.append(dict(split=split,expert=k,sites=int(mask.sum()),**r))
            print(split,[sum(r['bad'] for r in records if r['split']==split and r['tag']==t)
                         for t in models],flush=True)
    table(out/'secants.csv',records)


if __name__=='__main__':
    main(options(spatial=True))
