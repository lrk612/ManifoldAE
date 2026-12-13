"""Local 1D charts on the circle vs a global learned 2D loop."""

import numpy as np
import torch
from interval import affine, parts, relu, basis
from measure import load, ab, native, scan
from manifolds.run import prepare


def det(u, v):
    return u[0] * v[1] - u[1] * v[0]


def pieces(model, pr):
    base = model.autoencoder
    x = np.zeros((80, 3))
    x[:64, :2] = 0.99 * pr
    x[64:, 2] = base.time_embed(torch.tensor([[0.99]], dtype=torch.double)).numpy()[0]
    e = base.encoder
    m = model.moe.experts[0].encoder
    first = affine(e[0], x)
    for a, b in parts(0, 2 * np.pi, first):
        second = affine(e[2], relu(first, (a + b) / 2))
        for c, d in parts(a, b, second):
            h = affine(e[4], relu(second, (c + d) / 2))
            expert = affine(m[0], h)
            for l, r in parts(c, d, expert):
                yield l, r, affine(m[2], relu(expert, (l + r) / 2))


def winding(model, pr):
    blocks = list(pieces(model, pr))
    t = 2 * np.pi * np.arange(8192) / 8192
    _, z, _, _ = ab(model, pr, t)
    z = z[:, 0]
    center = z.mean(0)
    angles = np.unwrap(np.arctan2(z[:, 1] - center[1], z[:, 0] - center[0]))
    turns = (angles[-1] - angles[0]) / (2 * np.pi)
    print('sampled turns', turns, 'angle steps', np.diff(angles).min(), np.diff(angles).max())
    mid = np.array([(a + b) / 2 for a, b, e in blocks])
    true = ab(model, pr, mid)[1][:, 0]
    np.testing.assert_allclose(np.stack([e @ basis((a + b) / 2) for a, b, e in blocks]), true, atol=1e-10)
    # d arg(z-c) / d theta has sign det(z-c, z') where z = A cos + B sin + C.
    values = []
    for a, b, e in blocks:
        A, B, C = e.T
        U, V, W = det(C - center, B), -det(C - center, A), det(A, B)
        t = np.arctan2(V, U) % np.pi
        values.extend(U * np.cos(u) + V * np.sin(u) + W for u in [a, b, t, t + np.pi] if a <= u <= b)
    print('det(z-c,zprime) over', len(blocks), 'pieces, min max', min(values), max(values))


if __name__ == '__main__':
    pr = prepare('circle', 1)[0].projection_matrix.astype('d')
    winding(load('circle', k=1, d=2), pr)
    other = load('circle', k=2, d=2)
    q = native('circle', 8192)
    val = scan(other, pr, q)
    print('D2 two-expert forcing', 'forced errors', np.sqrt(np.mean(val['individual'] ** 2, axis=0)))
