"""Evaluate chart interfaces at t=.99. Analytic coordinates are used only for testing.

Each differing pair of neighboring grid labels contributes one crossing, found by
bisection. Quantiles are over these crossings, not arc-length-weighted integrals.
No observed boundary returns None for seam metrics, never a zero error.
Run from the repo root with python experiments/atlas/transition.py --grid 96.
"""

import argparse
import csv
import math
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from core.model import MoE_BottleneckNet
from manifolds.datasets import ManifoldDataset

SYSTEMS = ('circle', 'sphere', 'torus', 'mobius', 'klein')
OUT = HERE / 'out' / 'transition'
T = .99
TAU = 2 * math.pi


def _native(name, q):
    u = q[:, 0] * TAU
    c, s = u.cos(), u.sin()
    if name == 'circle':
        return torch.stack((c, s), 1)
    v = q[:, 1]
    if name == 'sphere':
        b = math.pi * (v - .5)
        return torch.stack((c*b.cos(), s*b.cos(), b.sin()), 1)
    if name == 'mobius':
        w = v - .5
        r = 1 + w*(u/2).cos()
        return torch.stack((r*c, w*(u/2).sin(), r*s), 1)
    b = v * TAU
    if name == 'torus':
        r = 1 + .5*b.cos()
        return torch.stack((r*c, r*s, .5*b.sin()), 1)
    r, w = 2 + b.cos(), b.sin()
    return torch.stack((r*c, r*s, w*(u/2).cos(), w*(u/2).sin()), 1) / 3


def _features(model, x):
    return model.autoencoder.encode(T*x, x.new_full((len(x), 1), T))


def _boundaries(model, name, obs, n):
    d = 1 if name == 'circle' else 2
    size = n*n if d == 1 else n
    axis = (torch.arange(size, dtype=torch.float64) + .5) / size
    q = axis[:, None] if d == 1 else torch.cartesian_prod(axis, axis)
    ids = torch.arange(len(q)).reshape([size]*d)
    x = _native(name, q) @ obs
    radius = (x - x.mean(0)).square().sum(1).mean().sqrt().item()
    gate = model.moe.gate

    def pick(points):
        return gate(_features(model, points)).argmax(1)

    label = torch.cat([pick(b) for b in x.split(4096)])
    points, offsets, ends = [], [], []
    for k in range(d):
        adjacent = ids.roll(-1, dims=k)
        if k == 0 and name in ('mobius', 'klein'):
            adjacent[-1] = ids[0].flip(0)
        if k == 1 and name in ('sphere', 'mobius'):
            adjacent[:, -1] = ids[:, -1]
        other = label[adjacent.reshape(-1)]
        crossed = other != label
        points.append(q[crossed])
        ends.append(other[crossed])
        # Continue on the parameter cover across the twist, not across the interior.
        step = torch.zeros_like(q[crossed])
        step[:, k] = 1/size
        offsets.append(step)

    left = torch.cat(points)
    right = left + torch.cat(offsets)
    if not len(left):
        return radius, left, None, None, 0, None
    a = pick(_native(name, left) @ obs)
    for _ in range(32):
        mid = (left + right)/2
        same = pick(_native(name, mid) @ obs) == a
        left[same], right[~same] = mid[same], mid[~same]
    b = pick(_native(name, right) @ obs)
    if (a == b).any():
        raise ValueError('Could not bracket the change of label.')
    width = ((_native(name, right) - _native(name, left)) @ obs).norm(dim=1)
    return radius, (left+right)/2, a, b, int((b != torch.cat(ends)).sum()), width.max().item()


def _derivative(fn, x, basis):
    # Each column is a tangent direction. Forward AD also supports smooth activations.
    columns = []
    for direction in basis.unbind(-1):
        y, dy = torch.func.jvp(fn, (x,), (direction,))
        columns.append(dy)
    return y, torch.stack(columns, -1)


def _tube(name, obs, q, radius):
    """Unit tangent frame and an on-manifold star at three physical scales."""
    d = q.shape[1]
    identity = torch.eye(d, dtype=q.dtype).expand(len(q), -1, -1)
    x, raw = _derivative(lambda u: _native(name, u) @ obs, q, identity)
    frame, r = torch.linalg.qr(raw, mode='reduced')
    if d == 1:
        dirs = q.new_tensor([[1.], [-1.]])
    else:
        ang = torch.arange(8, dtype=q.dtype) * (TAU/8)
        dirs = torch.stack((ang.cos(), ang.sin()), 1)
    steps = (radius*q.new_tensor([.25, .5, 1.])[:, None, None]*dirs).reshape(-1, d)
    if name == 'sphere':
        # Avoid the longitude singularity by following actual great circles.
        dist = steps.norm(dim=1)[:, None]
        ring = x[:, None]*dist.cos() + ((steps/dist) @ frame.mT)*dist.sin()
        return x, frame, ring, torch.ones(ring.shape[:2], dtype=torch.bool)
    samples = q[:, None] + steps @ torch.linalg.inv(r).mT
    valid = torch.ones(samples.shape[:2], dtype=torch.bool)
    if name == 'mobius':
        valid = (samples[:, :, 1] >= 0) & (samples[:, :, 1] <= 1)
    ring = (_native(name, samples.flatten(0, 1)) @ obs).reshape(len(q), -1, x.shape[1])
    return x, frame, ring, valid

def _interface(model, name, obs, q, a, b, radius, tol):
    x, tangent, ring, valid = _tube(name, obs, q, radius)
    d = tangent.shape[-1]
    identity = torch.eye(d, dtype=q.dtype).expand(len(q), -1, -1)
    base = model.autoencoder
    moe = model.moe

    def chart(k):
        expert = moe.experts[k]
        encode = lambda inputs: expert.encoder(_features(model, inputs))
        decode = lambda z: base.decode(expert.decoder(z))
        return encode, decode

    def reconstruct(branch):
        enc, dec = branch
        return lambda inputs: dec(enc(inputs))

    def frob(j):
        return torch.linalg.matrix_norm(j) / math.sqrt(d)

    def directed(first, second):
        # tau_ji = phi_j o psi_i. Round-trip error is also decoded so arbitrary
        # changes of latent coordinate scale cannot shrink this score directly.
        phi, psi = first
        other = reconstruct(second)
        z = phi(x)
        y, dy = _derivative(psi, z, identity)
        across, da = _derivative(lambda t: other(psi(t)), z, identity)
        back, db = _derivative(lambda t: phi(other(psi(t))), z, identity)
        return {
            'transition': (across-y).norm(dim=1),
            'transition_c1': frob(da-dy)/frob(dy).clamp_min(1e-12),
            'cycle_z': (back-z).norm(dim=1),
            'cycle': (psi(back)-y).norm(dim=1),
            'cycle_jac': frob(db-identity),
        }

    first, second = chart(a), chart(b)
    fa, fb = reconstruct(first), reconstruct(second)
    ya, ja = _derivative(fa, x, tangent)
    yb, jb = _derivative(fb, x, tangent)
    side = torch.maximum((ya-x).norm(dim=1), (yb-x).norm(dim=1))
    h, g = moe.expert_outputs(_features(model, x))
    y_soft = base.decode((g[:, :, None]*h).sum(1))
    y_post = (g[:, :, None]*base.decode(h.flatten(0, 1)).view(len(x), g.shape[1], -1)).sum(1)
    stats = {
        'gap': (ya-yb).norm(dim=1),
        'side': side,
        'c1': frob(ja-jb),
        'identity_c1': torch.maximum(frob(ja-tangent), frob(jb-tangent)),
        'soft_feature': (y_soft-x).norm(dim=1),
        'soft_output': (y_post-x).norm(dim=1),
    }
    # Retain the larger of the two directional discrepancies at each crossing.
    ab, ba = directed(first, second), directed(second, first)
    stats.update({k: torch.maximum(ab[k], ba[k]) for k in ab})

    flat = ring.flatten(0, 1)
    def valid_on(fn):
        errors = torch.cat([(fn(t)-t).norm(dim=1) for t in flat.split(2048)])
        return (errors.reshape(valid.shape) <= tol) | ~valid

    # This is accuracy on a finite stencil. Neither threshold implies invertibility.
    both = side <= tol
    overlap = both & valid_on(fa).all(1) & valid_on(fb).all(1)
    return stats, both, overlap


@torch.inference_mode(False)
@torch.no_grad()
def evaluate(model, name, n=96, *, seed=1, overlap_radius=.02, tolerance=.05):
    """Return per-crossing median, P95 and max, and the fraction of usable seams.

    Expects a CPU float64 MoE with globally shared encoder/decoder. The grid has
    n*n samples on all five systems. Radius and tolerance are fractions of the
    RMS centered input radius. C0, side, transition, cycle, soft_feature and
    soft_output are in observation units. C1 is the RMS tangent derivative jump.
    """
    if name not in SYSTEMS or n < 8 or overlap_radius <= 0 or tolerance <= 0:
        raise ValueError('Invalid system, grid or tolerance')
    p = next(model.parameters())
    if p.device.type != 'cpu' or p.dtype != torch.float64:
        raise ValueError('Pass a CPU float64 model')
    obs = torch.from_numpy(ManifoldDataset(name, n_steps=5000, high_dim=64, seed=seed,
                                         noise=0.).projection_matrix).T.double()
    states = [(m, m.training) for m in model.modules()]
    try:
        model.eval()
        scale, q, a, b, third, width = _boundaries(model, name, obs, n)
        out = dict(system=name, grid=n, edges=len(q), third_intervenes=third, width_max=width,
                   radius=scale, tolerance=tolerance, overlap_radius=overlap_radius,
                   both_ok=None, overlap=None)
        fields = ('gap', 'side', 'c1', 'identity_c1', 'soft_feature', 'soft_output',
                  'transition', 'transition_c1', 'cycle_z', 'cycle', 'cycle_jac')
        rows = {key: [] for key in fields}
        both = overlap = 0
        if len(q):
            labels = torch.stack((a, b), 1).sort(1).values
            for i, j in torch.unique(labels, dim=0).tolist():
                chosen = (labels[:, 0] == i) & (labels[:, 1] == j)
                for chunk in q[chosen].split(256):
                    stats, ok, usable = _interface(model, name, obs, chunk, i, j,
                                                   scale*overlap_radius, scale*tolerance)
                    both += int(ok.sum())
                    overlap += int(usable.sum())
                    for key in fields:
                        rows[key].append(stats[key])
            out.update(both_ok=both/len(q), overlap=overlap/len(q))
        for key in fields:
            quantiles = [None]*3
            if rows[key]:
                values = torch.cat(rows[key])
                if not torch.isfinite(values).all():
                    raise ValueError(f'Nonfinite values in {key}')
                quantiles = np.quantile(values.numpy(), [.5, .95, 1.]).tolist()
            for suffix, value in zip(('median', 'p95', 'max'), quantiles):
                out[f'{key}_{suffix}'] = value
        return out
    finally:
        for module, state in states:
            module.training = state


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid', type=int, default=96)
    parser.add_argument('--systems', nargs='+', choices=SYSTEMS, default=SYSTEMS)
    parser.add_argument('--log', type=Path, default=ROOT/'log')
    args = parser.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    rows = []
    for name in args.systems:
        d = 1 if name == 'circle' else 2
        model = MoE_BottleneckNet(64, intrinsic_dim=d, n_experts=2*d)
        weights = args.log/name/'x64_z64'/'seed1'/'MoE'/'model.pth'
        model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
        result = evaluate(model.double(), name, args.grid)
        rows.append(result)
        print(name, {k:result[k] for k in ('edges', 'gap_median', 'c1_median',
                                         'overlap', 'cycle_jac_p95')}, flush=True)
    with (OUT/f'seams_{args.grid}.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
