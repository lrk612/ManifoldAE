"""Transfer fixed-chart losses to held-out meshes and known tangent planes."""
import argparse
from collections import Counter
import torch

from chart_conditional import penalty as covariance
from chart_direction import penalty as direction,TAGS
from chart_tracks import variants
from held_pairs import check
from pilot import OUT,SHAPES,load,prepare
from report import table
from step_eval import explicit,same_cover
from step_overlap import differential,overlap
from step_probe import probe
from topology import ManifoldDataset,_mesh
from verify import encode


MODES = ('code_cov','noise_cov',*TAGS)


def fit(net,x):
    """No trajectories or geometric labels. Fit on the original candidate sets."""
    def penalties(*args):
        return {**covariance(*args),**direction(*args)}
    ids = torch.arange(len(x),device=x.device)
    empty = ids.new_empty((0,2))
    return variants(net,x,(x,ids,empty),penalty=penalties,tags=MODES)


def frame_errors(B,J,Q):
    """Frobenius energies on orthonormal tangent columns and their complement."""
    tangent = J@Q
    residual = B@tangent-Q
    normal = J-tangent@Q.mT
    leakage = ((B.mT@B)*(normal@normal.mT)).sum((1,2))
    return residual.square().sum((1,2)),leakage.clamp_min(0.)


def inverse_bound(B,J,Q):
    """An exact tangent inverse fixes the normal response of the composition."""
    A = J@Q
    T = B@A
    normal = J-A@Q.mT
    if (torch.linalg.svdvals(A)[:,-1]<=1.e-10).any():
        raise ValueError('Cannot use the inverse bound on a singular tangent map.')
    L = torch.linalg.solve(A,normal)
    defect = torch.linalg.matrix_norm(T-Q,ord=2)
    exact = torch.linalg.matrix_norm(L)
    return exact,(1.-defect).clamp_min(0.)*exact


@torch.no_grad()
def measure(net,x,Q,scale,certificate=False):
    h = encode(net,x)
    logits = net.moe.gate(h)
    use = logits.amax(1,keepdim=True)-logits<.5
    owner = logits.argmax(1)
    energies = []
    bounds = []
    hard = torch.zeros_like(x)
    for k,e in enumerate(net.moe.experts):
        ids = torch.where(use[:,k])[0]
        if not len(ids):
            raise ValueError('Empty candidate chart.')
        for idx in ids.split(1024):
            z = e.encoder(h[idx])
            J = torch.func.jacrev(lambda u:e.encoder(encode(net,u)).sum(0))(x[idx]).transpose(0,1)
            y,B = differential(lambda v:net.autoencoder.decode(e.decoder(v)),z)
            a,b = frame_errors(B,J,Q[idx])
            if certificate:
                exact,lower = inverse_bound(B,J,Q[idx])
                if (lower>b.sqrt()+1.e-8).any():
                    raise ArithmeticError('Invalid pointwise normal response bound.')
                bounds.append(torch.stack((exact,lower),1))
            err = (y-x[idx]).norm(dim=1)*scale
            energies.append(torch.stack((a,b,err),1))
            pick = owner[idx]==k
            hard[idx[pick]] = y[pick]
    t,n,err = torch.cat(energies).T
    if not torch.isfinite(torch.stack((t,n,err))).all():
        raise ArithmeticError('Invalid frame derivative.')
    soft = torch.cat([net(.99*u,u.new_full((len(u),1),.99))[0] for u in x.split(256)])
    rms = lambda y:float((y-x).norm()*scale/len(x)**.5)
    extra = {}
    if bounds:
        exact,lower = torch.cat(bounds).T
        if not torch.isfinite(exact).all():
            raise ValueError('Nonfinite inverse bound.')
        extra = dict(exact_rms=float(exact.square().mean().sqrt()),
                     lower_rms=float(lower.square().mean().sqrt()))
    return dict(**extra,hard=rms(hard),soft=rms(soft),support=len(t),errors=int((err>.05).sum()),
                worst=float(err.max()),tangent_rms=float(t.mean().sqrt()),
                normal_rms=float(n.mean().sqrt()),normal_max=float(n.max().sqrt()))


def inputs(name,device,seed):
    model = load(name,'matched12/refine0' if seed==1 else f'cross{seed}',device)
    if model.data_seed!=seed:
        raise ValueError('Mismatched projection.')
    ds,x,truth,ts,_ = prepare(name,seed)
    if seed!=1:
        ts = model.switch_time
    return model.eval().requires_grad_(False),x.to(device),ds,truth,ts


@torch.no_grad()
def run(name,cfg,builder=None,*,moving=False):
    dest = OUT/cfg.tag/str(cfg.seed)/name
    dest.mkdir(parents=True,exist_ok=False)
    net,x,_,_,ts = inputs(name,cfg.device,cfg.seed)
    if builder is not None:
        models,records = builder(net,x)
    elif cfg.observed:
        from observed_step import variants as update
        models,records = update(net,x)
    else:
        models,records = fit(net,x)
    table(dest/'strength.csv',records)
    # Only evaluation sees the analytic parameterization.
    n = cfg.size
    obs,basis = _mesh(name,n*n if name=='circle' else n)[:2]
    pr = torch.as_tensor(ManifoldDataset(name,high_dim=64,seed=cfg.seed).projection_matrix,
                         dtype=torch.double,device=x.device)
    pts = torch.as_tensor(obs,device=x.device)@pr.T
    Q = torch.linalg.qr(pr@torch.as_tensor(basis,device=x.device),mode='reduced').Q
    scale = len(pts)**.5/(pts-pts.mean(0)).norm()
    # A routing experiment changes support intentionally. Still check every Soft output.
    if moving:
        matches = {k:same_cover({k:m},pts[:256].float(),ts)[k] for k,m in models.items()}
    else:
        matches = same_cover(models,pts[:256].float(),ts)
    rows = []
    for tag,model in models.items():
        noisy = explicit(model,x[:128],ts)
        model.double()
        detail = measure(model,pts,Q,scale,cfg.observed)
        probe_stats = probe(model,pts,Q)
        cross = overlap(model,pts)
        counts = Counter()
        for r in check(model,x.double(),pts):
            counts.update({k:r[k] for k in ('test_bad','test_flat','test_pairs','train_bad','cross_bad')})
        if detail['support']!=probe_stats['sites']:
            raise ValueError('Changed tangent sample set.')
        rows.append(dict(name=name,seed=cfg.seed,tag=tag,K=model.moe.n_experts,d=Q.size(2),
                         soft_check=matches[tag],noisy_check=noisy,**detail,**counts,**probe_stats,**cross))
        print(name,cfg.seed,tag,detail['errors'],counts['test_bad'],probe_stats['domain_bad'],
              cross['outside'],detail['normal_rms'],flush=True)
    table(dest/'metrics.csv',rows)


def main(builder=None,*,moving=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('names',nargs='+',choices=SHAPES)
    p.add_argument('--device',default='cuda')
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--size',type=int,default=64)
    p.add_argument('--observed',action='store_true',default=builder is not None)
    cfg = p.parse_args()
    torch.set_num_threads(1)
    for name in cfg.names:
        run(name,cfg,builder,moving=moving)


if __name__=='__main__':
    main()
