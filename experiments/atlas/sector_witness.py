"""Replay one baseline collision and the most separated remaining Top1 example."""
import argparse
import numpy as np
import torch

from flow_test import heldout
from join_collision import Lorenz
from join_witness import plane
from pilot import OUT,prepare
from report import rows,table
from sector_split import load_model
from verify import encode


def examples():
    original = [r for r in rows(OUT/'joinWitness'/'witness.csv') if r['root']=='1']
    yield 'baseline',int(original[0]['seed']),[
        (int(r['path'])*2000+int(r['frame']),float(r['fraction'])) for r in original]
    folder = OUT/'sectorVerified/diffusion/test0'
    candidates = [r for seed in (11,17,23) for r in rows(folder/f'lorenz_{seed}_charts.csv')
                  if r['arm']=='residual' and r['confirmed']=='1']
    worst = max(candidates,key=lambda r:float(r['restart_distance']))
    yield 'remaining',int(worst['seed']),[(int(worst[key]),float(worst['restart_'+frac]))
                                         for key,frac in [('first','u'),('second','v')]]


@torch.no_grad()
def run(tag):
    path = OUT/tag/'examples.csv'
    if path.exists():
        raise FileExistsError(path)
    ds,train,*_ = prepare('lorenz',1)
    radius = float((train-train.mean(0)).square().sum(1).mean().sqrt())
    oracle = Lorenz(ds,heldout(ds).double())
    records = []
    for case,seed,roots in examples():
        arcs = []
        for idx,s in roots:
            raw = oracle.curve(idx,True)(np.r_[s,np.linspace(0.,1.,101)]).T
            arcs.append((raw-oracle.stats[0])/oracle.stats[1])
        x = torch.from_numpy(np.stack(arcs))@oracle.pr.T
        mid,axes = plane(x)
        coords = (x-mid)@axes/radius
        for arm in ('difference','residual'):
            net = load_model('sectorSplit',seed,arm).double()
            h = encode(net,x.flatten(0,1))
            owner = net.moe.gate(h).argmax(1)
            f,_ = net.moe.expert_outputs(h)
            index = torch.arange(len(h))
            rec = net.autoencoder.decode(f[index,owner]).view_as(x)
            code = torch.stack([e.encoder(h) for e in net.moe.experts],1)[index,owner].view(2,-1,2)
            selected = owner.view(2,-1)
            projected = (rec-mid)@axes/radius
            if (case=='baseline' and arm=='difference') or (case=='remaining' and arm=='residual'):
                if selected[0,0]!=selected[1,0] or (code[0,0]-code[1,0]).norm()>1.e-10:
                    raise ValueError('Could not reproduce the selected contact')
            for side,(idx,s) in enumerate(roots):
                for j in range(x.size(1)):
                    u,v = coords[side,j].tolist()
                    a,b = projected[side,j].tolist()
                    z1,z2 = code[side,j].tolist()
                    records.append(dict(case=case,seed=seed,arm=arm,side=side,index=idx,
                                        step=j,fraction=s if j==0 else (j-1)/100,expert=int(selected[side,j]),
                                        x=u,y=v,rx=a,ry=b,z1=z1,z2=z2,
                                        error=float((rec[side,j]-x[side,j]).norm()/radius)))
    path.parent.mkdir(exist_ok=True,parents=True)
    table(path,records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
