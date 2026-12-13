"""Double-precision piecewise scan of all ReLU boundaries on a clean circle."""

import numpy as np
import torch


def affine(layer, A):
    y = layer.weight.numpy() @ A
    y[:, -1] += layer.bias.numpy()
    return y


def basis(t):
    return np.array([np.cos(t), np.sin(t), 1.0])


def parts(lo, hi, A):
    # roots of a*cos(t)+b*sin(t)+c within the current open interval
    a, b, c = A.T
    scale = np.hypot(a, b)
    ok = scale > np.abs(c)
    phase = np.arctan2(b[ok], a[ok])
    delta = np.arccos(-c[ok] / scale[ok])
    roots = np.r_[phase + delta, phase - delta] % (2 * np.pi)
    edges = np.unique(np.r_[lo, roots[(roots > lo + 1e-12) & (roots < hi - 1e-12)], hi])
    return zip(edges[:-1], edges[1:])


def relu(A, t):
    return A * ((A @ basis(t)) > 0)[:, None]


def enumerate_pieces(model, pr):
    base = model.autoencoder
    q = model.moe.gate
    assert len(model.moe.experts) in (1, 2)
    obs = pr.shape[0]
    x = np.zeros((obs + 16, 3))
    x[:obs, :2] = 0.99 * pr
    x[obs:, 2] = base.time_embed(torch.tensor([[0.99]], dtype=torch.double)).numpy()[0]
    e = base.encoder
    first = affine(e[0], x)
    for a, b in parts(0, 2 * np.pi, first):
        second = affine(e[2], relu(first, (a + b) / 2))
        for c, d in parts(a, b, second):
            h = affine(e[4], relu(second, (c + d) / 2))
            query = affine(q.query_net[0], h)
            expert = [affine(m.encoder[0], h) for m in model.moe.experts]
            for l, r in parts(c, d, np.vstack([query] + expert)):
                u = (l + r) / 2
                gw = affine(q.query_net[2], relu(query, u))
                s = q.expert_embeddings.numpy() @ gw * q.scale
                z = np.vstack([affine(m.encoder[2], relu(aa, u)) for m, aa in zip(model.moe.experts, expert)])
                delta = (s[0] - s[1])[None] if len(s) == 2 else np.zeros_like(s[:1])
                for left, right in parts(l, r, delta):
                    pick = int(np.argmax(s @ basis((left + right) / 2)))
                    yield left, right, pick, z, s


def run(seed):
    from measure import load, ab
    from manifolds.run import prepare

    pr = prepare('circle', 1)[0].projection_matrix.astype('d')
    model = load('circle', seed)
    blocks = list(enumerate_pieces(model, pr))
    mid = np.array([(a + b) / 2 for a, b, *other in blocks])
    logits, lat, *_ = ab(model, pr, mid)
    zz = np.vstack([z @ basis(t) for t, (a, b, k, z, s) in zip(mid, blocks)])
    ss = np.vstack([s @ basis(t) for t, (a, b, k, z, s) in zip(mid, blocks)])
    np.testing.assert_allclose(zz, lat[:, :, 0], atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(ss, logits, atol=1e-10, rtol=1e-10)
    print(
        'PCA-free direct comparison to PyTorch',
        seed,
        'blocks',
        len(blocks),
        'maxerr',
        np.abs(zz - lat[:, :, 0]).max(),
        np.abs(ss - logits).max(),
    )
    for j in [0, 1]:
        slopes = []
        entries = []
        total = 0.0
        for idx, (a, b, k, z, s) in enumerate(blocks):
            if k != j:
                continue
            total += b - a
            if blocks[idx - 1][2] != j:
                entries.append(np.degrees(a))
            # Derivative z' = -A*sin(theta) + B*cos(theta).
            # Include the endpoints and every interior root of z''.
            A, B, C = z[j]
            t = np.arctan2(-A, B) % np.pi
            for theta in [a, b, t, t + np.pi]:
                if a <= theta <= b:
                    slopes.append(-A * np.sin(theta) + B * np.cos(theta))
        print(
            'RESULT',
            seed,
            j,
            entries,
            'degrees',
            'share',
            total / (2 * np.pi),
            'range',
            min(slopes),
            max(slopes),
        )
        assert len(entries) == 1 and (min(slopes) > 0 or max(slopes) < 0)


if __name__ == '__main__':
    import sys

    for seed in map(int, sys.argv[1:]):
        run(seed)
