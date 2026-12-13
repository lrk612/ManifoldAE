"""Local coordinate diagnostics on native surfaces (sampled tests, not global injectivity proofs)."""

import numpy as np
import torch
from measure import native, load, save, outputs
from manifolds.run import prepare
from manifolds.datasets import klein_embedding
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull


def surface(name, u, v):
    if name == 'klein':
        return klein_embedding(u, v)
    if name == 'torus':
        r = 1 + 0.5 * np.cos(v)
        return np.c_[r * np.cos(u), r * np.sin(u), 0.5 * np.sin(v)]
    if name == 'mobius':
        r = 1 + v * np.cos(u / 2)
        return np.c_[r * np.cos(u), v * np.sin(u / 2), r * np.sin(u)]


def geometry(name, n):
    q = native(name, n)
    if name == 'sphere':
        triangles = ConvexHull(q).simplices
        ij = np.concatenate([triangles[:, [i, (i + 1) % 3]] for i in range(3)])
        i, j = np.unique(np.sort(ij, axis=1), axis=0).T

        def interp(s, t):
            x = (1 - t[:, None]) * q[i[s]] + t[:, None] * q[j[s]]
            return x / np.linalg.norm(x, axis=1, keepdims=True)

        return q, i, j, np.ones(len(i)), interp, None
    m = int(np.sqrt(n))
    grid = np.arange(n).reshape(m, m)
    u = (np.arange(n) // m + 0.5) * 2 * np.pi / m
    v = (np.arange(n) % m + 0.5) / m
    if name == 'mobius':
        v -= 0.5
    else:
        v *= 2 * np.pi
    np.testing.assert_allclose(surface(name, u, v), q, atol=1e-12)
    along = np.roll(grid, -1, axis=0)
    wrap = np.ones((m, m))
    if name in ('mobius', 'klein'):
        along[-1] = grid[0, ::-1]
        wrap[-1] = -1
    across = grid[:, :-1] if name == 'mobius' else grid
    i = np.r_[grid.ravel(), across.ravel()]
    j = np.r_[along.ravel(), (grid[:, 1:] if name == 'mobius' else np.roll(grid, -1, axis=1)).ravel()]
    cart = np.r_[wrap.ravel(), np.ones(across.size)]

    def interp(s, t):
        return surface(
            name,
            u[i[s]] + (s < n) * t * 2 * np.pi / m,
            v[i[s]] + (s >= n) * t * (1 if name == 'mobius' else 2 * np.pi) / m,
        )

    h = 1e-5
    tangent = np.stack(
        [
            (surface(name, u + h, v) - surface(name, u - h, v)) / (2 * h),
            (surface(name, u, v + h) - surface(name, u, v - h)) / (2 * h),
        ],
        axis=-1,
    )
    return q, i, j, cart, interp, tangent


@torch.enable_grad()
def jacobian(model, pr, points):
    q = torch.from_numpy(points).requires_grad_()
    x = q @ torch.from_numpy(pr.T)
    h = model.autoencoder.encode(0.99 * x, x.new_full((len(x), 1), 0.99))
    k = model.moe.gate(h).argmax(1)
    z = torch.stack([m.encoder(h) for m in model.moe.experts], dim=1)
    routed = z[torch.arange(len(k)), k]
    jac = np.stack(
        [torch.autograd.grad(routed[:, l].sum(), q, retain_graph=True)[0].numpy() for l in range(2)], axis=1
    )
    return k.numpy(), jac, routed.detach().numpy()


def evaluate(name, n):
    model = load(name, 1)
    pr = prepare(name, 1)[0].projection_matrix.astype('d')
    q, i, j, cart, interp, tangent = geometry(name, n)
    labs, jacs, z = [
        np.concatenate(group)
        for group in zip(*(jacobian(model, pr, block) for block in np.array_split(q, n // 4096)))
    ]
    if name == 'sphere':
        det = (q * np.cross(jacs[:, 0], jacs[:, 1])).sum(1)
    else:
        det = np.linalg.det(jacs @ tangent)
    match = labs[i] == labs[j]
    inversion = match & (det[i] * det[j] * cart < 0)
    # Label components respect both periodicity and non-orientable identifications.
    graph = coo_matrix((np.ones(match.sum()), (i[match], j[match])), shape=(n, n))
    count, labels = connected_components(graph, directed=False)
    summary = []
    for k in np.unique(labs):
        use = labs == k
        sizes = np.unique(labels[use], return_counts=True)[1]
        summary.append(
            dict(
                name=name,
                n=n,
                expert=k,
                size=use.sum(),
                components=len(sizes),
                outside_largest=use.sum() - max(sizes),
                edges=(match & use[i]).sum(),
                sign_changes=(inversion & use[i]).sum(),
            )
        )
    # At edges where Top1 changes, solve for the equal-logit position on the surface.
    s = np.flatnonzero(~match)
    a, b = labs[i[s]], labs[j[s]]
    m = np.arange(len(s))
    lo = np.zeros(len(s))
    hi = np.ones(len(s))
    for _ in range(22):
        mid = (lo + hi) / 2
        x = torch.from_numpy(interp(s, mid) @ pr.T)
        h = model.autoencoder.encode(0.99 * x, x.new_full((len(x), 1), 0.99))
        logits = model.moe.gate(h).numpy()
        left = logits[m, a] > logits[m, b]
        lo = np.where(left, mid, lo)
        hi = np.where(left, hi, mid)
    edge = logits[m, a] >= logits.max(1) - 1.0e-5
    f = outputs(model, x)[5].numpy()
    gap = np.linalg.norm(f[m, a] - f[m, b], axis=1)[edge]
    print('REGIONS', summary, flush=True)
    joint = dict(
        name=name,
        n=n,
        candidates=len(s),
        boundaries=edge.sum(),
        median=np.median(gap),
        q95=np.quantile(gap, 0.95),
        maximum=gap.max(),
    )
    print('GAP', joint, flush=True)
    return summary, joint


if __name__ == '__main__':
    sums = []
    gaps = []
    for n in [16384, 65536]:
        for name in ['sphere', 'torus', 'mobius', 'klein']:
            s, g = evaluate(name, n)
            sums += s
            gaps.append(g)
            save('surface_regions.csv', sums)
            save('surface_seams.csv', gaps)
