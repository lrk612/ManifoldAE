"""Separate tangent transport and normal suppression at fixed chart coordinates."""
import numpy as np
import torch

import chart_tracks
from chart_conditional import conditional,derivatives,moments
from pilot import neighbors
from step_eval import arguments


TAGS = ('normal_cov','along_cov','preserve_cov','matched_cov')


def tangent(x,d):
    """Leading d principal directions in each 32-point observation neighborhood."""
    if not 0<d<=x.size(1) or len(x)<=d:
        raise ValueError('Insufficient observations or invalid dimension.')
    ids = neighbors(x,min(len(x)-1,31))
    blocks,ratios = [],[]
    for a,i in zip(x.split(1024),ids.split(1024)):
        cloud = torch.cat((a[:,None],x[i]),1)
        _,s,v = np.linalg.svd((cloud-cloud.mean(1,keepdim=True)).cpu().numpy(),full_matrices=False)
        if not np.isfinite(s).all() or (s[:,d-1]<=1.e-10*s[:,0]).any():
            raise ValueError('No resolved d-plane in a training neighborhood.')
        blocks.append(torch.as_tensor(v[:,:d].copy()).to(x))
        ratios.append(torch.as_tensor(s[:,d-1]/s[:,0]).to(x))
    return torch.cat(blocks),torch.cat(ratios)


def split_noise(J,Q,white):
    """Q has orthonormal rows. Match total code noise in whitened chart units."""
    parallel = (J@Q.mT)@Q
    normal = J-parallel
    S,T = parallel@parallel.mT,normal@normal.mT
    full = J@J.mT
    torch.testing.assert_close(S+T,full,rtol=1.e-7,atol=1.e-10)
    def trace(A):
        return (white.T@A@white).diagonal(dim1=-2,dim2=-1).sum(-1)
    fraction = (trace(T)/trace(full).clamp_min(1.e-25)).clamp(0.,1.)
    return S,T,parallel,fraction


def penalty(base,expert,local,x,z,w,radius):
    dA,dy,J = derivatives(base,expert,local,x,z)
    Q,ratio = tangent(x,z.size(1))
    S,T,parallel,fraction = split_noise(J,Q,local.precondition)
    ids = neighbors((z-local.origin)@local.precondition,min(32,len(x)-1))
    C,cross,energy = moments(x,z,ids)
    sigma2 = (.01/.99)**2
    result = {}
    for tag,cov in zip(TAGS,(T,S,S+T,fraction[:,None,None]*(S+T))):
        # Only the projection target changes the cross covariance. All models
        # normalize by the same clean energy, including preserve_cov.
        keep = sigma2 if tag=='preserve_cov' else 0.
        stats = C,cross+keep*parallel,energy
        G,H,info = conditional(dA,dy,stats,w,radius,sigma2*cov,keep*Q.size(1))
        info.update(normal_fraction=float(fraction.mean()),weak=int((ratio<.05).sum()))
        result[tag] = G,H,info
    return result


def candidates(cfg,net,x):
    return chart_tracks.variants(net,x,chart_tracks.training(cfg,x),penalty=penalty,tags=TAGS)[0]


if __name__=='__main__':
    chart_tracks.run(arguments(),penalty=penalty,tags=TAGS)
