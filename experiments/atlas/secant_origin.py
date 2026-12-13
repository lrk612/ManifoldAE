"""Diagnose held-out residual secants with rho >= 1. No injectivity inference.

For displacement gain g and cosine c of the reconstruction relative to x,
rho**2 = (g-1)**2 + 2*g*(1-c). Thus either angular or amplitude error can
break the residual bound without an encoding collision.
"""
import math

import torch

from verify import encode

EPS = 1.e-12
METRICS = ('rho', 'dx', 'dz', 'slope', 'relative', 'tangent', 'gain', 'cosine')
COUNTS = ('flat', 'scaled_near', 'scaled_separated', 'near', 'both_near',
          'reversed', 'separated', 'angle_needed')


def _dist(a, b):
    return torch.cdist(a, b, compute_mode='donot_use_mm_for_euclid_dist')


def _reference(x, z, block):
    """Median code slope to each anchor's nearest distinct training site."""
    slopes = []
    for start in range(0, len(x), block):
        s = slice(start, start+block)
        dist = _dist(x[s], x)
        dx, j = dist.masked_fill_(dist <= EPS, float('inf')).min(1)
        valid = dx.isfinite()
        slopes.append((z[s]-z[j]).norm(dim=1)[valid]/dx[valid])
    values = torch.cat(slopes) if slopes else x.new_empty(0)
    return float(values.quantile(.5)) if len(values) else None


def _jacobians(decode, z):
    """Decoder columns at each site. Use forward AD since d is small."""
    basis = torch.eye(z.shape[1], device=z.device, dtype=z.dtype)
    def columns(q):
        return torch.stack([torch.func.jvp(decode, (q,), (v.expand_as(q),))[1]
                            for v in basis], dim=-1)
    return torch.cat([columns(q) for q in z.split(512)])


def _measure(x, z, rec, jac, scale, i, j, rho):
    a, b, c = x[i]-x[j], z[i]-z[j], rec[i]-rec[j]
    dx, dz, dr = (v.norm(dim=1) for v in (a, b, c))
    slope, gain = dz/dx, dr/dx
    relative = slope/scale if scale else torch.full_like(dx, float('nan'))
    cosine = (a*c).sum(1)/(dx*dr)
    cosine = cosine.clamp(-1., 1.).masked_fill(gain <= EPS, float('nan'))

    # Both endpoints see the same latent secant. Their pushforwards are
    # invariant to invertible affine code changes with compensating decoder.
    def stretch(idx):
        return torch.bmm(jac[idx], b.unsqueeze(2)).squeeze(2).norm(dim=1)/dx
    left, right = stretch(i), stretch(j)
    tangent = torch.maximum(left, right)
    values = torch.stack((rho, dx, dz, slope, relative, tangent, gain, cosine), 1)
    near = (gain <= .1) & (tangent <= .1)
    counts = torch.stack((slope <= 1.e-10, relative <= .1, relative >= .5,
                          near, near & (relative <= .1), cosine < -EPS,
                          (gain >= .5) & (torch.minimum(left, right) >= .5),
                          (gain > EPS) & (gain < 2)), 1)
    return values, counts


def _summary(x, z, rec, jac, scale, cut, ids, cross, block):
    """Stream rectangular cross pairs or the strict upper test triangle."""
    residual = rec-x
    pairs = x.new_zeros((), dtype=torch.long)
    counts = pairs.new_zeros(len(COUNTS))
    valid = pairs.new_zeros(len(METRICS))
    total = x.new_zeros(len(METRICS))
    low, high = torch.full_like(total, float('inf')), torch.full_like(total, -float('inf'))
    worst_i = worst_j = None
    worst = [None]*len(METRICS)
    peak = -1.
    bad = 0
    first, stop = (0, cut) if cross else (cut, len(x))
    for start in range(first, stop, block):
        col = cut if cross else start
        rows = slice(start, min(start+block, stop))
        dx = _dist(x[rows], x[col:])
        use = dx > EPS
        if not cross:
            use = use.triu(diagonal=1)
        pairs += use.sum()
        rho = _dist(residual[rows], residual[col:])/dx.clamp_min_(EPS)
        idx = (use & (rho >= 1)).nonzero()
        bad += len(idx)
        if not len(idx):
            continue
        for part in idx.split(4096):
            a, b = part.unbind(1)
            i, j = a+start, b+col
            vals, flags = _measure(x, z, rec, jac, scale, i, j, rho[a, b])
            counts += flags.sum(0)
            ok = vals.isfinite()
            valid += ok.sum(0)
            total += vals.masked_fill(~ok, 0.).sum(0)
            low = torch.minimum(low, vals.masked_fill(~ok, float('inf')).amin(0))
            high = torch.maximum(high, vals.masked_fill(~ok, -float('inf')).amax(0))
            value, pos = vals[:, 0].max(0)
            if float(value) > peak:
                peak = float(value)
                worst_i, worst_j = int(ids[i[pos]]), int(ids[j[pos]])
                worst = vals[pos].tolist()
    row = dict(pair_type='cross' if cross else 'test', pairs=int(pairs), bad=bad,
               worst_i=worst_i, worst_j=worst_j, **dict(zip(COUNTS, counts.tolist())))
    if not scale:
        row['scaled_near'] = row['scaled_separated'] = row['both_near'] = None
    row['cosine_valid'] = int(valid[-1])
    for name, n, lo, hi, s, w in zip(METRICS, valid.tolist(), low.tolist(), high.tolist(),
                                      total.tolist(), worst):
        row[name+'_min'] = lo if n else None
        row[name+'_mean'] = s/n if n else None
        row[name+'_max'] = hi if n else None
        row['worst_'+name] = w if w is not None and math.isfinite(w) else None
    return row


@torch.inference_mode(False)
@torch.no_grad()
def inspect(net, x, test, block=256):
    """Return two rows per expert using the same U and pairs as held_pairs.

    All metric summaries and flags refer to failing pairs only. Flags overlap.
    flat replicates held_pairs' raw slope <= 1e-10. scaled_near and
    scaled_separated use slope / train_nn_slope <= 0.1 and >= 0.5 respectively.
    tangent is the larger endpoint stretch. near requires gain and both
    stretches <= 0.1. both_near also requires scaled_near. separated requires
    all three >= 0.5. reversed requires cosine < -1e-12. angle_needed counts
    nonzero gain below 2, where gain alone cannot account for failure.
    worst_i and worst_j index the original splits, zero-based, train first for
    cross pairs. Missing calibration or undefined angles are reported as None.
    """
    if x.dtype != torch.double or test.dtype != torch.double or block <= 0:
        raise ValueError('Expected float64 observations and a positive block size')
    points = torch.cat([x, test])
    h = torch.cat([encode(net, part) for part in points.split(512)])
    scores = net.moe.gate(h)
    support = scores.amax(1, keepdim=True)-scores < .5
    if not (points.isfinite().all() and scores.isfinite().all()):
        raise FloatingPointError('Nonfinite observation or gate score')
    ids = torch.cat([torch.arange(len(v), device=x.device) for v in (x, test)])
    rows = []
    for k, expert in enumerate(net.moe.experts):
        mask = support[:, k]
        cut = int(mask[:len(x)].sum())
        p, idx = points[mask], ids[mask]
        f, z = expert(h[mask])
        rec = net.autoencoder.decode(f)
        scale = _reference(p[:cut], z[:cut], block)
        jac = _jacobians(lambda q: net.autoencoder.decode(expert.decoder(q)), z) if len(p) > cut else None
        if not (rec.isfinite().all() and z.isfinite().all() and (jac is None or jac.isfinite().all())):
            raise FloatingPointError('Nonfinite chart output or derivative')
        for cross in (False, True):
            stats = _summary(p, z, rec, jac, scale, cut, idx, cross, block)
            rows.append(dict(expert=k, train_support=cut, test_support=len(p)-cut,
                             train_nn_slope=scale, **stats))
    return rows
