"""Measure chart compatibility on the two observed endpoints of each temporal switch."""
import math

import torch

from verify import encode


def _directed(net,i,j,h,unit):
    """Follow tau_ji then tau_ij, differentiating the composite at z_i."""
    base = net.autoencoder
    first,second = net.moe.experts[i],net.moe.experts[j]
    z = first.encoder(h)
    eye = torch.eye(z.shape[1],device=z.device,dtype=z.dtype)

    def path(code):
        y = base.decode(first.decoder(code))
        moved = second.encoder(encode(net,y))
        across = base.decode(second.decoder(moved))
        back = first.encoder(encode(net,across))
        return y,across,back,moved

    # One JVP per intrinsic direction for the whole batch. Each row is independent.
    columns = []
    for v in eye:
        (y,across,back,moved),diff = torch.autograd.functional.jvp(path,z,v.expand_as(z))
        columns.append(diff[:3])
    dy,da,db = (torch.stack(c,-1) for c in zip(*columns))
    norm = torch.linalg.matrix_norm
    dz = norm(dy)
    cycle = base.decode(first.decoder(back))
    stats = dict(transition=(across-y).norm(dim=1)*unit,
                 transition_z=(moved-second.encoder(h)).norm(dim=1),
                 cycle=(cycle-y).norm(dim=1)*unit,
                 cycle_z=(back-z).norm(dim=1),
                 transition_c1=norm(da-dy)/dz,
                 cycle_jac=norm(db-eye)/math.sqrt(len(eye)))
    return y,stats


@torch.inference_mode(False)
@torch.no_grad()
def transition_check(net,tracks,scale,owner=None):
    """Per-edge worst over both endpoints and directions, then P95 and maximum.

    Observation errors use per-component RMSE times scale. Latent errors are raw
    L2 distances and depend on chart units. Jacobian residuals are relative
    Frobenius norms against D psi_i and the identity respectively.
    """
    if tracks.ndim!=3 or not all(tracks.shape) or not math.isfinite(scale) or scale<=0:
        raise ValueError('Expected nonempty tracks [trajectory,time,D] and a positive scale.')
    labels = tracks.shape[:2]
    if owner is None:
        scores = torch.cat([net.moe.gate(encode(net,x)) for x in tracks.flatten(0,1).split(512)])
        if not torch.isfinite(scores).all():
            raise ValueError('Nonfinite gate scores.')
        owner = scores.argmax(1).reshape(labels)
    if owner.shape!=labels or owner.dtype!=torch.long or owner.min()<0 or owner.max()>=len(net.moe.experts):
        raise ValueError('Expected one valid long expert index per frame.')
    owner = owner.to(tracks.device)
    a,b = torch.where(owner[:,:-1]!=owner[:,1:])
    pairs = torch.stack([owner[a,b],owner[a,b+1]],1).sort(1).values
    fields = ('gap','side','transition','transition_z','cycle','cycle_z','transition_c1','cycle_jac')
    values = {k:[] for k in fields}
    unit = float(scale)/math.sqrt(tracks.shape[-1])
    for i,j in pairs.unique(dim=0).tolist():
        edge = torch.where((pairs[:,0]==i)&(pairs[:,1]==j))[0]
        for ids in edge.split(256):
            start = a[ids],b[ids]
            x = torch.stack([tracks[start],tracks[a[ids],b[ids]+1]],1).flatten(0,1)
            h = encode(net,x)
            u,f = _directed(net,i,j,h,unit)
            v,g = _directed(net,j,i,h,unit)
            stats = {k:torch.maximum(f[k],g[k]) for k in f}
            stats['gap'] = (u-v).norm(dim=1)*unit
            stats['side'] = torch.maximum((u-x).norm(dim=1),(v-x).norm(dim=1))*unit
            for k,val in stats.items():
                values[k].append(val.reshape(-1,2).amax(1))
    result = dict(switch_count=len(a))
    for k,parts in values.items():
        p95 = maximum = None
        if parts:
            vector = torch.cat(parts)
            if not torch.isfinite(vector).all():
                raise ValueError(f'Nonfinite {k}. Check inputs and decoder Jacobians.')
            p95,maximum = float(vector.quantile(.95)),float(vector.max())
        result[k+'_p95'],result[k+'_max'] = p95,maximum
    return result
