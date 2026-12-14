"""Check what the observed endpoints reveal about a continuous chart crossing."""
import math

import torch

from spatial_fit import margins
from verify import encode


@torch.no_grad()
def corners(net,k,packed,pair,p,unit):
    """Count roots, not edge pairs. Several roots can share the same four corners."""
    points,ids,_ = packed
    n = len(pair)
    if pair.shape!=(n,2) or p.shape!=(n,2,points.size(1)) or pair.dtype!=torch.long:
        raise ValueError('Expected two edges and two observations per crossing.')
    if points.dtype!=torch.double or p.dtype!=torch.double or not (0.<unit<math.inf):
        raise ValueError('Expected double observations and positive finite normalization.')
    if ((pair<0)|(pair>=len(ids))).any():
        raise ValueError('Invalid edge index.')

    counts = pair.new_zeros(7)
    maximum = p.new_zeros(3)
    for start in range(0,n,256):
        sl = slice(start,start+256)
        q = p[sl]
        # Segment IDs skip the last frame of each run. Add one after looking up ids.
        left = ids[pair[sl]]
        x = points[torch.stack([left,left+1],2)]
        obs = torch.cat([x.flatten(1,2),q],1).flatten(0,1)
        h = encode(net,obs)
        margin = margins(net,h)[:,k].view(-1,6)
        expert = net.moe.experts[k]
        z = expert.encoder(h)
        y = net.autoencoder.decode(expert.decoder(z)).view_as(obs)
        if not all(torch.isfinite(v).all() for v in (margin,z,y,obs)):
            raise ValueError('Nonfinite crossing or endpoint.')

        # Four cross-edge comparisons, excluding duplicates and domain boundaries.
        def cross(v):
            return (v[:,0,:,None]-v[:,1,None,:]).norm(dim=-1)
        r = (y-obs).view(len(q),6,-1)
        residual = r[:,:4].reshape_as(x)
        inside = margin[:,:4]>0.
        dx = cross(x)
        valid = inside[:,:2,None]&inside[:,None,2:]&(dx>1.e-12)
        number = valid.sum((1,2))
        full = number==4
        bad = (valid&(cross(residual)>=dx)).any((1,2))
        point = (residual.norm(dim=-1)*unit>.05).any((1,2))
        flags = (number==0,(number>0)&~full,full,bad,full&bad,full&point,full&~(bad|point))
        counts += torch.stack(flags).sum(1)

        # Use the actual residual difference, even for numerically inexact roots.
        def gap(v):
            return (v[:,-2]-v[:,-1]).norm(dim=-1)
        dist = gap(q)
        if (dist<=1.e-12).any():
            raise ValueError('Coincident observations at a crossing.')
        code = gap(z.reshape(len(q),6,-1))
        decoded = gap(y.reshape(len(q),6,-1))*unit
        error = (gap(r)/dist-1.).abs()
        maximum = torch.maximum(maximum,torch.stack([code,decoded,error]).amax(1))
    if not torch.isfinite(maximum).all():
        raise ValueError('Nonfinite crossing diagnostics.')
    keys = ('none','partial','full','violated','full_violated','full_point','full_clean')
    return dict(roots=n,**dict(zip(keys,counts.tolist())),
                code_gap_max=float(maximum[0]),decode_gap_max=float(maximum[1]),
                ratio_error_max=float(maximum[2]))
