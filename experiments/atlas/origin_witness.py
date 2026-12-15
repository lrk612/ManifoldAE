"""Refine an observed chart collision on the neural map, for evaluation only."""
import argparse

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
import torch

from pilot import OUT, load
from report import table
import topology
from transition import _features, _native


@torch.no_grad()
def evaluate(net,q,lift,name,k):
    x = _native(name,torch.as_tensor(q,dtype=torch.double).reshape(-1,2)) @ lift
    h = _features(net,x)
    g = net.moe.gate(h)
    gap = g[:,k]-torch.cat([g[:,:k],g[:,k+1:]],dim=1).amax(1)
    f,z = net.moe.experts[k](h)
    y = net.autoencoder.decode(f)
    return [u.numpy() for u in (x,z,gap,y)]


def match(net,other,lift,name,k,n):
    axis = (np.arange(n)+.5)/n
    q = np.stack(np.meshgrid(axis,axis,indexing='ij'),axis=-1).reshape(-1,2)
    x,z,g,_ = [np.concatenate(col) for col in zip(*(
        evaluate(net,b,lift,name,k) for b in np.array_split(q,n//4)))]
    h = np.concatenate([evaluate(other,b,lift,name,k)[2] for b in np.array_split(q,n//4)])
    ids = np.where((g>.1)&(h>.1))[0]
    if len(ids)<2:
        raise ValueError('Insufficient common interior')
    _,near = cKDTree(z[ids]).query(z[ids],k=min(len(ids),32))
    a,b = np.broadcast_to(ids[:,None],near.shape).ravel(),ids[near].ravel()
    different = a<b
    a,b = a[different],b[different]
    # Start with close codes whose observations are far apart. Refine one
    # endpoint inside its local neighborhood, without touching any weight.
    far = np.linalg.norm(x[a]-x[b],axis=1)>.25
    a,b = a[far],b[far]
    ratio = np.linalg.norm(z[a]-z[b],axis=1)/np.linalg.norm(x[a]-x[b],axis=1)
    for j in np.argsort(ratio)[:100]:
        i,l = a[j],b[j]
        def residual(t):
            return evaluate(net,t,lift,name,k)[1][0]-z[i]
        result = least_squares(residual,q[l],bounds=(q[l]-2/n,q[l]+2/n),
                               xtol=1e-14,ftol=1e-14,gtol=1e-14,max_nfev=50)
        pair = np.stack([q[i],result.x])
        points,code,gap,_ = evaluate(net,pair,lift,name,k)
        if (np.linalg.norm(code[0]-code[1])<1e-10 and np.linalg.norm(points[0]-points[1])>.25
                and min(gap)>.05 and min(evaluate(other,pair,lift,name,k)[2])>.05):
            return pair
    raise ValueError('No verified common-interior witness')


def run(name,seed,tag,n):
    before = load(name,f'originD2/transfer/diffusion/s{seed}').double()
    after = load(name,f'originAlign/distilled/transfer/diffusion/s{seed}').double()
    projection = topology.ManifoldDataset(name,high_dim=64,seed=1).projection_matrix
    lift = torch.from_numpy(projection).T.double()
    stats = [topology.evaluate(net,name,n,.5) for net in (before,after)]
    k = max(stats[0]['by_expert'],key=lambda r:r['overlap_pairs'])['expert']
    pair = match(before,after,lift,name,k,n)
    rows = []
    for model,net,report in zip(('original','strong'),(before,after),stats):
        x,z,g,y = evaluate(net,pair,lift,name,k)
        summary = dict(name=name,seed=seed,model=model,expert=k,grid=n,
                       A_pairs=report['overlap_pairs'],U_pairs=report['U']['overlap_pairs'],
                       U_flips=report['U']['flips'],U_sigma=report['U']['sigma_min'],
                       x_distance=np.linalg.norm(x[0]-x[1]),z_distance=np.linalg.norm(z[0]-z[1]),
                       decoded_distance=np.linalg.norm(y[0]-y[1]))
        for i in (0,1):
            rows.append(dict(**summary,point=i,u=pair[i,0],v=pair[i,1],z1=z[i,0],z2=z[i,1],
                             margin=g[i],error=np.linalg.norm(y[i]-x[i])))
        print(summary,flush=True)
    dest = OUT/tag
    dest.mkdir(exist_ok=True,parents=True)
    table(dest/f'{name}.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('name',choices=['torus','klein'])
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--grid',type=int,default=192)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.name,args.seed,args.tag,args.grid)
