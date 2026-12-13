"""Independent checks for collision pairs including a margin bound along each path."""
import csv
import numpy as np
import torch
import folds as f


def margin_bound(segments, expert):
    # Segment endpoints must line up, including any analytic identifications.
    a, b = segments[:, :2], segments[:, 2:]
    assert np.all(np.linalg.norm(f.native(a[1:]) - f.native(b[:-1]), axis=1) < 1.0e-10)
    # Bounds for speed per unit change of u and v in native coordinates.
    du, dv = {
        'sphere': (1, 0.5),
        'torus': (1.5, 0.5),
        'mobius': (np.hypot(1.5, 0.25), 1 / f.tau),
        'klein': (np.hypot(3, 0.5) / 3, 1 / 3),
    }[f.shape]
    v = np.abs(a - b) @ np.array([du, dv]) * f.tau
    # Bound the variation of each pairwise gate logit margin along each segment.
    norm = lambda x: np.linalg.norm(x, ord=2)
    gate = f.model.moe.gate
    e = gate.expert_embeddings.numpy()
    L = 0.99 * norm(f.pr)
    for seq in (f.model.autoencoder.encoder, gate.query_net):
        for layer in seq:
            if isinstance(layer, torch.nn.Linear):
                L *= norm(layer.weight.numpy())
    L *= np.linalg.norm(e - e[expert], axis=1).max() * gate.scale
    # Midpoint test on subintervals. Each point is at most 1/(2*m) from
    # its nearest midpoint. Increase m until all logit margins stay positive.
    lower = np.inf
    for i in range(24):
        mid = (a + b) / 2
        log = np.concatenate([f.logits(p) for p in np.array_split(mid, (len(mid) + 2047) // 2048)])
        margin = log[:, expert] - np.delete(log, expert, axis=1).max(1)
        if np.any(margin <= 0):
            raise ValueError('Path leaves the selected region.')
        bound = margin - v * L / 2
        split = bound <= 0
        if not split.all():
            lower = min(lower, bound[~split].min())
        if not split.any():
            return L, 2**i, lower
        a, b = np.vstack((a[split], mid[split])), np.vstack((mid[split], b[split]))
        v = np.tile(v[split] / 2, 2)
    raise AssertionError('path unresolved')


def verify(r):
    p = np.array([[float(r[a]), float(r[b])] for a, b in [('u1', 'v1'), ('u2', 'v2')]])
    k = int(r['expert'])
    path = np.loadtxt(
        f.OUT / f"{f.shape}_{r['grid']}_component{r['component']}_path.csv",
        delimiter=',',
        skiprows=1,
        ndmin=2,
    )
    assert np.max(np.abs(f.native(p) - f.native(np.array([path[0, :2], path[-1, 2:]])))) < 1.0e-10
    L, m, lb = margin_bound(path, k)
    x = f.native(p) @ f.pr.T
    z = f.encode(p, k)
    assert np.linalg.norm(z[0] - z[1]) < 1.0e-10
    e = np.eye(2) * 1.0e-7
    jac = np.stack([(f.encode(p + ee, k) - f.encode(p - ee, k)) / 2.0e-7 for ee in e], axis=2)
    det = np.linalg.det(jac)
    # Independent float32 check using the full hard forward pass.
    f.model.float()
    t = torch.full((2, 1), 0.99)
    inputs = 0.99 * torch.from_numpy(x).float()
    y, weights = f.model(inputs, t, hard=True)
    assert (weights.squeeze(-1).argmax(-1) == k).all()
    h = f.model.autoencoder.encode(inputs, t)
    z32 = f.model.moe.experts[k].encoder(h).numpy()
    f.model.double()
    return dict(
        system=f.shape,
        grid=r['grid'],
        expert=k,
        component=r['component'],
        dx=np.linalg.norm(x[0] - x[1]),
        dz=np.linalg.norm(z[0] - z[1]),
        dz_fp32=np.linalg.norm(z32[0] - z32[1]),
        dy_fp32=torch.norm(y[0] - y[1]).item(),
        det1=det[0],
        det2=det[1],
        L=L,
        finest_subdivisions=m,
        margin_bound=lb,
    )


if __name__ == '__main__':
    out = []
    for path in sorted(f.OUT.glob('*_*_folds.csv')):
        f.load(path.name.split('_')[0])
        for r in csv.DictReader(path.open()):
            item = verify(r)
            out.append(item)
            print(item)
    f.save(f.OUT / 'verified.csv', out)
