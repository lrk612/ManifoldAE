"""Audit equal candidate counts on training data and fixed analytic evaluation grids."""
import argparse
import copy
import numpy as np
import torch

from ability_fit import ARMS, checkpoint
from ability_flow import ROOTS, coverage, matched_margin, observe
from pilot import OUT, SHAPES, load, prepare
from report import table
from topology import _mesh, _surface


def grid(name,projection,n=256):
    # Same quadrature as score.scan, including the interior strip on Mobius.
    if name=='mobius':
        i = np.arange(n*n)
        q = _surface(name,(i//n+.5)*2*np.pi/n,(i%n+.5)/n-.5)
    else:
        q = _mesh(name,n*n if name=='circle' else n)[0]
    return torch.from_numpy(q@projection.T)


@torch.no_grad()
def run(tag,name,seed):
    path = OUT/tag/f'{name}_{seed}_width.csv'
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    source = checkpoint(name,seed)
    base = load(name,source).double()
    ds,x,*_ = prepare(name,base.data_seed)
    x = x.double()
    radius = (x-x.mean(0)).square().sum(1).mean().sqrt()
    pts = grid(name,ds.projection_matrix)
    h,before,err = observe(base,pts,radius)
    ht,train,_ = observe(base,x,radius)
    rows = []
    for root,arm in [('original','start')]+[(r,a) for r in ROOTS for a in ARMS]:
        gate = copy.deepcopy(base.moe.gate)
        if arm!='start':
            ck = torch.load(OUT/root/arm/f's{seed}'/f'{name}.pth',map_location='cpu',weights_only=True)
            if (ck['source'],ck['arm'])!=(source,arm):
                raise ValueError('Gate mismatch')
            gate.load_state_dict(ck['gate'])
        after,trained = gate(h),gate(ht)
        a,b = before.argmax(1),after.argmax(1)
        i = torch.arange(len(h))
        old,new = err[i,a],err[i,b]
        for policy,width in [('raw',.5),('matched',matched_margin(train,trained))]:
            extra = int((trained>=trained.amax(1,keepdim=True)-width).sum())-len(train)
            mask = after>=after.amax(1,keepdim=True)-width
            rows.append(dict(name=name,seed=seed,data_seed=base.data_seed,root=root,arm=arm,
                             policy=policy,train_extra=extra,points=len(pts),radius=float(radius),
                             changed=int((a!=b).sum()),failed=int((new>.05).sum()),
                             strict_failed=int((new>.01).sum()),strict_old=int((old>.01).sum()),
                             strict_bad=int((mask & (err>.01)).sum()),
                             strict_damaged=int(((old<=.01)&(new>.01)).sum()),
                             **coverage(after,err,width)))
    table(path,rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('name',choices=SHAPES)
    p.add_argument('--seed',type=int,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.tag,args.name,args.seed)
