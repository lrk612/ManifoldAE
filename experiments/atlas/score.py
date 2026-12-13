"""Evaluate on independent samples and the physical boundary, with no training labels."""
import argparse
import csv
import numpy as np
import torch
import topology
import transition
from pilot import OUT, SHAPES, load


@torch.no_grad()
def scan(net, name, n=256, margin=.5, *, seed=1):
    if getattr(net,'data_seed',seed)!=seed:
        raise ValueError('Chart and observation projections differ')
    # Match the original midpoint quadrature used by charts/manifolds/measure.py.
    if name == 'mobius':
        i = np.arange(n*n)
        q = topology._surface(name, (i//n+.5)*2*np.pi/n, (i%n+.5)/n-.5)
    else:
        q = topology._mesh(name, n**2 if name=='circle' else n)[0]
    pr = topology.ManifoldDataset(name, high_dim=64, seed=seed).projection_matrix
    points = torch.from_numpy(q @ pr.T)
    radius = (points-points.mean(0)).square().sum(1).mean().sqrt()
    err = []
    base = net.autoencoder
    for x in points.split(1024):
        h = base.encode(.99*x, x.new_full((len(x),1),.99))
        f,p = net.moe.expert_outputs(h)
        logits = net.moe.gate(h)
        support = logits >= logits.amax(1,keepdim=True) - margin
        y = base.decode(f.flatten(0,1)).unflatten(0,p.shape)
        diff = (y-x[:,None]).norm(dim=-1)
        hard = diff.gather(1,p.argmax(1,keepdim=True)).squeeze(1)
        soft = ((y*p[...,None]).sum(1)-x).norm(dim=1)
        blend = soft  # Keep the original output-mixture column for existing CSV readers.
        worst = (diff*support).amax(1)
        err.append(torch.stack([hard,soft,blend,worst],1))
    errors = torch.cat(err)/radius
    out = {}
    for key, a in zip(('hard','soft','blend','support'),errors.T):
        out[key] = a.square().mean().sqrt().item()
        out[key+'_max'] = a.max().item()
        out[key+'_ok'] = (a <= .05).double().mean().item()
    return out


def score(tag,name,n,margin):
    net = load(name,tag).double().eval()
    row = dict(tag=tag, name=name, K=net.moe.n_experts, margin=margin)
    row.update(scan(net,name,margin=margin))
    report = topology.evaluate(net,name,n*n if name=='circle' else n,margin)
    for prefix,metrics in [('',report),('U_',report.get('U',{}))]:
        row.update({prefix+k:v for k,v in metrics.items() if k not in ('by_expert','U')})
    row.update({'seam_'+k:v for k,v in transition.evaluate(net,name,n).items()})
    print(tag,name,*(f'{k}={v:.5g}' for k,v in row.items() if k in
          ('hard','soft','hard_max','nondisk','flips','overlap_pairs','U_nondisk',
           'U_flips','U_overlap_pairs','seam_overlap','seam_gap_median','seam_c1_median')
          and v is not None),flush=True)
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tags',nargs='+')
    parser.add_argument('--names',nargs='+',default=SHAPES,choices=SHAPES)
    parser.add_argument('--n',type=int,default=96)
    parser.add_argument('--margin',type=float,default=.5)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for tag in args.tags:
        (OUT/tag).mkdir(parents=True,exist_ok=True)
        for name in args.names:
            row = score(tag,name,args.n,args.margin)
            path = OUT/tag/f'{name}_{args.n}_{args.margin:g}.csv'
            with path.open('w',newline='') as file:
                writer = csv.DictWriter(file,fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)
