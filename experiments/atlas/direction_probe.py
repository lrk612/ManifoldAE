"""Find the worst cross-split residual secant and separate angle from compression."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
import torch

from pilot import OUT,ROOT
from connected_fit import inputs
from coverage_probe import checkpoint
from flow_test import heldout
from verify import encode
from report import table


def radius(x):
    return np.linalg.norm(x-x.mean(0))/np.sqrt(len(x))


def angles(u,v):
    length = np.linalg.norm(v)
    gain = length/np.linalg.norm(u)
    cosine = np.dot(u,v)/(length*np.linalg.norm(u)) if length else None
    return gain,cosine


@torch.no_grad()
def worst(net,x,test):
    points = torch.cat((x,test))
    h = encode(net,points)
    scores = net.moe.gate(h)
    use = scores.amax(1,keepdim=True)-scores<.5
    probs = scores.softmax(1)
    n = len(x)
    best = None
    for k,expert in enumerate(net.moe.experts):
        a,b = np.flatnonzero(use[:n,k]),np.flatnonzero(use[n:,k])+n
        if not len(a) or not len(b):
            continue
        f,z = expert(h)
        y = net.autoencoder.decode(f).numpy()
        v,z = points.numpy(),z.numpy()
        r = y-v
        for start in range(0,len(a),256):
            part = a[start:start+256]
            dx = cdist(v[part],v[b])
            ratio = np.divide(cdist(r[part],r[b]),dx,out=np.zeros_like(dx),where=dx>1.e-12)
            i,j = np.unravel_index(ratio.argmax(),dx.shape)
            rho = ratio[i,j]
            if not rho or (best and rho<=best['rho']):
                continue
            u,w = part[i],b[j]
            dz = np.linalg.norm(z[u]-z[w])
            sx,sz = radius(v[a]),radius(z[a])
            gain,cos = angles(v[u]-v[w],y[u]-y[w])
            scale = radius(v[:n])
            best = dict(expert=k,train_id=u,test_id=w-n,rho=rho,dx=dx[i,j]/scale,dz=dz,
                        relative_slope=(dz/sz)/(dx[i,j]/sx) if sx and sz else None,
                        gain=gain,cosine=cos,train_error=np.linalg.norm(r[u])/scale,
                        test_error=np.linalg.norm(r[w])/scale,train_gate=float(probs[u,k]),
                        test_gate=float(probs[w,k]))
    if best is None:
        raise ValueError('No nonzero residual difference across the two splits.')
    return best


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('ks','lorenz'))
    p.add_argument('tag')
    p.add_argument('start')
    p.add_argument('--source',type=Path,default=ROOT)
    p.set_defaults(device='cpu')
    args = p.parse_args()
    torch.set_num_threads(1)
    folder = OUT/args.tag
    out = folder/'worst.csv'
    if out.exists():
        raise FileExistsError(out)
    model,_,train,_,_,ds = inputs(args)
    model.load_state_dict(checkpoint(folder/'clean'/f'{args.name}.pth')['model'])
    test = ds if args.name=='ks' else heldout(ds,20261215)
    metrics = worst(model.double(),train.double(),test.flatten(0,1).double())
    table(out,[dict(name=args.name,K=model.moe.n_experts,tag='clean',**metrics)])
