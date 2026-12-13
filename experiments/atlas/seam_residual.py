"""Separate shared reconstruction error from disagreement at Hard switches."""
import math

import torch


@torch.no_grad()
def residuals(labels, x, decoded, scale):
    """One row per switch in a single track, indexed by its first frame.

    The two experts are evaluated on both frames. Squared errors are averaged
    over frames and channels. Maxima use the framewise RMS of pde_transfer.
    The convex oracle may choose a different weight for each frame.
    """
    if (x.ndim != 2 or not x.shape[1] or labels.shape != (len(x),)
            or decoded.ndim != 3 or decoded.shape[::2] != x.shape):
        raise ValueError('Expected labels [N], observations [N,D] and decodes [N,K,D].')
    scale = float(scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Expected a positive finite scale.')
    if labels.dtype not in (torch.int32, torch.int64) or ((labels < 0) | (labels >= decoded.shape[1])).any():
        raise ValueError('Invalid expert index.')
    frame = torch.where(labels[:-1] != labels[1:])[0]
    if not len(frame):
        return []
    u, v = labels[frame], labels[frame+1]
    t = torch.stack((frame, frame+1), 1)
    a = decoded[t, u[:, None]] - x[t]
    b = decoded[t, v[:, None]] - x[t]
    if not (a.isfinite().all() and b.isfinite().all()):
        raise ValueError('Nonfinite residual at switch.')

    # For each endpoint the average squared expert error is |m|² + |d|².
    m, d = (a+b)*.5, (a-b)*.5
    common = m.square().mean(-1)*scale**2
    half = d.square().mean(-1)*scale**2
    common_max = common.amax(1).sqrt()
    half_max = half.amax(1).sqrt()
    worst = torch.maximum(a.square().mean(-1), b.square().mean(-1)).amax(1).sqrt()*scale

    # Closest point on m + s*d, -1 <= s <= 1. Equal outputs give s = 0.
    norm2 = d.square().sum(-1, keepdim=True)
    s = -(m*d).sum(-1, keepdim=True)/norm2.masked_fill(norm2 == 0, 1.)
    best = m + s.clamp(-1., 1.)*d
    convex = best.square().mean(-1).amax(1).sqrt()*scale
    stats = dict(total_sq=(common+half).mean(1), common_sq=common.mean(1),
                 half_sq=half.mean(1), common_max=common_max, half_max=half_max,
                 gap_max=2*half_max, worst_error=worst, convex_max=convex)
    indices = torch.stack((frame, u, v, worst <= .05, common_max > .05, convex > .05), 1)
    values = torch.stack(list(stats.values()), 1)
    return [dict(frame=i, from_k=j, to_k=k, both_ok=ok, common_fail=cm, convex_fail=cv,
                 **dict(zip(stats, row)))
            for (i,j,k,ok,cm,cv),row in zip(indices.tolist(), values.tolist())]
