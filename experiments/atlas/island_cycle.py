"""Inspect closed parameter fibers and replay one confirmed Klein collision."""
import argparse

import numpy as np
import torch

from island_surface import location,model
from join_train import network
from origin_witness import evaluate
from pilot import OUT
from report import rows,table
from topology import ManifoldDataset
from transition import _features,_native


def lines(net,lift,name,u,v):
    q = torch.cartesian_prod(u,v)
    x = _native(name,q)@lift
    s = net.moe.gate(_features(net,x))
    high,pick = s.topk(2)
    margin = s-high[:,:1]
    margin.scatter_(1,pick[:,:1],high[:,:1]-high[:,1:])
    return margin.unflatten(0,(len(u),len(v)))


def inspect(net,lift,name,n=192,fine=4096):
    # Only screen the v cycles at constant u. A miss does not imply a disk.
    u = (torch.arange(n,dtype=torch.double)+.5)/n
    low = torch.cat([lines(net,lift,name,t,u).amin(1) for t in u.split(16)])
    score,idx = low.max(0)
    v = torch.arange(fine,dtype=torch.double)/fine
    for k in range(low.size(1)):
        delta = lines(net,lift,name,u[idx[k]:idx[k]+1],v)[0,:,k]
        yield dict(expert=k,grid=n,probes=fine,top_lines=int((low[:,k]>0).sum()),
                   band_lines=int((low[:,k]>-.5).sum()),u=float(u[idx[k]]),coarse=float(score[k]),
                   minimum=float(delta.min()),top=int((delta>0).all()),band=int((delta>-.5).all()))


def example(folder,net,lift,name,seed):
    f = location('islandTransfer',name,'diffusion',seed)/'roots.csv'
    row, = [r for r in rows(f) if r['arm']=='island' and r['domain']=='A' and r['expert']=='3']
    if row['confirmed']!='1':
        raise ValueError('Unconfirmed reference')
    radius = float(row['radius'])
    q = np.array([[float(row[c+str(i)]) for c in 'uv'] for i in range(2)])
    x,z,g,y = evaluate(net,q,lift,name,3)
    if (not (g>0).all() or np.linalg.norm(z[0]-z[1])>=1.e-10 or
            abs(np.linalg.norm(x[0]-x[1])/radius-float(row['distance']))>1.e-9):
        raise ValueError('Changed example')
    records = []
    def append(t,kind):
        x,z,margin,y = evaluate(net,t,lift,name,3)
        for (u,v),(a,b),m,e in zip(t,z,margin,np.linalg.norm(y-x,axis=1)/radius):
            if m>-.5:
                records.append(dict(kind=kind,u=u,v=v,a=a,b=b,margin=m,error=e))
    append(q,'root')
    u = (np.arange(192)+.5)/192
    for part in np.array_split(np.stack(np.meshgrid(u,u),-1).reshape(-1,2),18):
        append(part,'mesh')
    table(folder/'klein_case.csv',records)


@torch.no_grad()
def run(tag,name,seed):
    folder = OUT/tag
    dest = folder/f'{name}_{seed}.csv'
    if dest.exists():
        raise FileExistsError(dest)
    folder.mkdir(exist_ok=True,parents=True)
    lift = torch.from_numpy(ManifoldDataset(name,high_dim=64,seed=1).projection_matrix.T).double()
    data = []
    for arm in ('difference','quarter','axis','island','restart'):
        if arm=='restart':
            net = network('joinDiff',name,seed,'difference').double()
        else:
            source = 'islandSurface' if arm in ('difference','quarter') else 'islandTransfer'
            net = model(location(source,name,'diffusion',seed),name,arm).double()
        data.extend(dict(name=name,seed=seed,arm=arm,**r) for r in inspect(net,lift,name))
        if (name,seed,arm)==('klein',17,'island'):
            example(folder,net,lift,name,seed)
    table(dest,data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--name',choices=('klein','torus'),required=True)
    p.add_argument('--seed',type=int,required=True)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
