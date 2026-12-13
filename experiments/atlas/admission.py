"""Admit a fitted cover using training observations alone, before any mesh evaluation."""
import argparse
import numpy as np
import torch

from pilot import SYSTEMS, OUT, prepare, load
from verify import encode, worst_secant
from report import table


@torch.no_grad()
def audit(net,x,d,margin=.5,tol=.05):
    if not np.isfinite([margin,tol]).all() or min(margin,tol)<=0:
        raise ValueError('Use a finite positive margin and tolerance.')
    radius = (x-x.mean(0)).square().sum(1).mean().sqrt()
    h = torch.cat([encode(net,pts) for pts in x.split(512)])
    logits = net.moe.gate(h)
    support = logits.amax(1,keepdim=True)-logits < margin
    if not support.any(1).all() or not torch.isfinite(logits).all() or not radius>0:
        raise ValueError('Invalid or degenerate input.')
    owner = logits.argmax(1)
    rows = []
    for i,exp in enumerate(net.moe.experts):
        mask = support[:,i]
        rid = int((owner==i).sum())
        row = dict(expert=i,owned=rid,supported=int(mask.sum()),max_error=None,
                   max_secant=None,accepted=0)
        if mask.sum()>=d+1:
            pts = x[mask]
            residual = net.autoencoder.decode(exp(h[mask])[0])-pts
            maximum = float(residual.norm(dim=1).max()/radius)
            rho = worst_secant(pts,residual)
            row.update(max_error=maximum,max_secant=rho,
                       accepted=int(rid>=d+1 and maximum<=tol and rho<1))
        rows.append(row)
    return rows


def examine(name,tag,attempt=0):
    net = load(name,tag).double().eval()
    x = prepare(name,net.data_seed)[1].double()
    rows = audit(net,x,SYSTEMS[name][0])
    records = [dict(name=name,seed=net.data_seed,tag=tag,attempt=attempt,**r) for r in rows]
    folder = OUT/'admission'/tag
    folder.mkdir(exist_ok=True,parents=True)
    table(folder/f'{name}.csv',records)
    print(tag,name,'violations',[r for r in rows if not r['accepted']][:3],flush=True)
    return all(r['accepted'] for r in rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tags',nargs='+')
    p.add_argument('--existing',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    folders = [OUT/t for t in args.tags or []]
    if args.existing:
        folders.extend(sorted((OUT/'general').glob('*/refined')))
    for folder in folders:
        for model in sorted(folder.glob('*.pth')):
            if model.stem in SYSTEMS:
                examine(model.stem,str(folder.relative_to(OUT)),int(folder.parent.name.split('_')[1])
                        if folder.parent.name.startswith('retry') else 0)
