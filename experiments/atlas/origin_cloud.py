"""Export common chart points for drawing the two diagnostic collisions."""
import argparse
import numpy as np
import torch

from origin_witness import evaluate
from pilot import OUT, load
from report import rows
import topology


def cloud(folder,name,n):
    info = rows(folder/f'{name}.csv')
    seed = int(info[0]['seed'])
    k = int(info[0]['expert'])
    tags = [f'originD2/transfer/diffusion/s{seed}',f'originAlign/distilled/transfer/diffusion/s{seed}']
    lift = torch.from_numpy(topology.ManifoldDataset(name,high_dim=64,seed=1).projection_matrix).T.double()
    pair = np.array([[float(r['u']),float(r['v'])] for r in info[:2]])
    axis = (np.arange(n)+.5)/n
    q = np.vstack((pair,np.stack(np.meshgrid(axis,axis,indexing='ij'),axis=-1).reshape(-1,2)))
    shared = np.ones(len(q),bool)
    codes = []
    for j,tag in enumerate(tags):
        net = load(name,tag).double()
        x,z,g,_ = [np.concatenate(col) for col in zip(*(
            evaluate(net,b,lift,name,k) for b in np.array_split(q,n//4)))]
        shared &= g>0
        codes.append(z)
        ref = np.array([[float(r['z1']),float(r['z2'])] for r in info[2*j:2*j+2]])
        np.testing.assert_allclose(z[:2],ref,rtol=0,atol=1e-10)
    if not shared[:2].all():
        raise ValueError('Lost a witness')
    # Choose a display axis that preserves the observed distance of this pair.
    axis = x[1]-x[0]
    axis /= np.linalg.norm(axis)
    y = x-x[shared].mean(0)
    residual = y-(y@axis)[:,None]*axis
    transverse = np.linalg.svd(residual[shared],full_matrices=False)[2][0]
    if transverse[np.argmax(np.abs(transverse))]<0:
        transverse *= -1
    shown = y @ np.stack([axis,transverse],axis=1)
    np.savez_compressed(folder/f'{name}.npz',obs=shown[shared],original=codes[0][shared],
                        strong=codes[1][shared],expert=k,seed=seed)
    print(name,k,int(shared.sum())-2,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='originWitness')
    p.add_argument('--grid',type=int,default=256)
    args = p.parse_args()
    torch.set_num_threads(1)
    for name in ('torus','klein'):
        cloud(OUT/args.source,name,args.grid)
