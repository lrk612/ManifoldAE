"""Check overlap maps on all ordered pairs and triples of supported charts."""
import argparse
import copy
from itertools import permutations

import torch

from pilot import OUT,SHAPES,load,prepare
from chart_step import variants
from report import table
from topology import _mesh,ManifoldDataset
from verify import encode,evaluate


def differential(fn,z):
    eye = torch.eye(z.size(1),device=z.device,dtype=z.dtype)
    cols = []
    for v in eye:
        y,t = torch.func.jvp(fn,(z,),(v.expand_as(z),))
        cols.append(t)
    return y,torch.stack(cols,2)


@torch.no_grad()
def overlap(net,x):
    def support(h):
        s = net.moe.gate(h)
        return s.amax(1,keepdim=True)-s<.5
    def code(k,x):
        return net.moe.experts[k].encoder(encode(net,x))
    def decode(k,z):
        return net.autoencoder.decode(net.moe.experts[k].decoder(z))
    h = encode(net,x)
    use = support(h)
    jac,roundtrip,triple = [],[],[]
    outside = 0
    for i,j in permutations(range(len(net.moe.experts)),2):
        ids = use[:,i]&use[:,j]
        if not ids.any():
            continue
        z = net.moe.experts[i].encoder(h[ids])
        y = decode(i,z)
        outside += int((~support(encode(net,y))[:,j]).sum())
        w,t = differential(lambda u:code(j,decode(i,u)),z)
        jac.append(torch.linalg.svdvals(t))
        _,back = differential(lambda u:code(i,decode(j,u)),w)
        eye = torch.eye(z.size(1),device=z.device,dtype=z.dtype)
        roundtrip.append(torch.linalg.matrix_norm(back@t-eye,ord=2))
        for k in torch.where(use[ids].any(0))[0].tolist():
            mask = use[ids,k]
            if k in (i,j):
                continue
            _,direct = differential(lambda u:code(k,decode(i,u)),z[mask])
            _,via = differential(lambda u:code(k,decode(j,u)),w[mask])
            norm = torch.linalg.matrix_norm
            triple.append(norm(via@t[mask]-direct)/norm(direct).clamp_min(1.e-12))
    if not jac:
        raise ValueError('No chart overlaps.')
    sv,cycle = torch.cat(jac),torch.cat(roundtrip)
    delta = torch.cat(triple) if triple else None
    return dict(ordered_pairs=len(sv),outside=outside,singular=int((sv[:,-1]<=1.e-8).sum()),
                transition_min=float(sv.min()),transition_max=float(sv.max()),
                roundtrip_max=float(cycle.max()),roundtrip_p95=float(cycle.quantile(.95)),
                ordered_triples=0 if delta is None else len(delta),
                triple_c1_max=None if delta is None else float(delta.max()),
                triple_c1_p95=None if delta is None else float(delta.quantile(.95)))


def run(cfg):
    folder = OUT/cfg.tag
    folder.mkdir(parents=True,exist_ok=True)
    for name in cfg.names:
        dest = folder/f'{name}.csv'
        if dest.exists():
            raise FileExistsError(dest)
        start = 'matched12/refine0' if cfg.seed==1 else f'cross{cfg.seed}'
        ref = load(name,start,cfg.device).eval().requires_grad_(False)
        models,log = variants(ref,prepare(name,cfg.seed)[1].to(cfg.device))
        mesh = _mesh(name,96**2 if name=='circle' else 96)[0]
        pr = ManifoldDataset(name,high_dim=64,seed=cfg.seed).projection_matrix
        x = torch.from_numpy(mesh@pr.T)
        rows = []
        for tag in ('base','safe'):
            model = copy.deepcopy(models[tag]).cpu().double()
            with torch.no_grad():
                stats = evaluate(model,x)
                metrics = overlap(model,x)
            rows.append(dict(name=name,seed=cfg.seed,tag=tag,**stats,**metrics,
                             strength_min=min(r['alpha'] for r in log) if tag=='safe' else 0.))
            print(name,cfg.seed,tag,stats['max_secant'],metrics['transition_min'],
                  metrics['triple_c1_max'],flush=True)
        table(dest,rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('seed',type=int)
    p.add_argument('names',nargs='+',choices=SHAPES)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args())
