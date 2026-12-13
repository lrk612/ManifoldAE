"""Leave the training set unchanged. Scan deterministic clean reconstructions on dense native grids."""

import csv

import numpy as np
import torch
from scipy.optimize import brentq

from control import OUT, base, net, path, variants
from manifolds.datasets import klein_embedding
from manifolds.run import SYSTEMS, prepare

torch.set_grad_enabled(False)
N = 65536


def load(name, seed=1, k=None, d=None, width=64):
    d = d or SYSTEMS[name][0]
    k = k or 2 * d
    model = net(d, k, width)
    p = path(name, k, d, width, seed)
    model.load_state_dict(torch.load(p, map_location='cpu', weights_only=True))
    old = base(name)
    assert all(torch.equal(v, old[a]) for a, v in model.autoencoder.state_dict().items())
    return model.eval().double()


def native(name, n=N):
    # Sphere: area-uniform Fibonacci nodes. Other surfaces: uniform parameters.
    i = np.arange(n, dtype=float) + 0.5
    if name == 'circle':
        a = i * 2 * np.pi / n
        return np.c_[np.cos(a), np.sin(a)]
    if name == 'sphere':
        z = 2 * i / n - 1
        p = np.pi * (3 - np.sqrt(5)) * i
        r = np.sqrt(1 - z * z)
        return np.c_[r * np.cos(p), r * np.sin(p), z]
    m = int(np.sqrt(n))
    assert m * m == n
    u = i.astype(int) // m + np.full(n, 0.5)
    u *= 2 * np.pi / m
    v = (i % m) / m
    if name == 'torus':
        v *= 2 * np.pi
        r = 1 + 0.5 * np.cos(v)
        return np.c_[r * np.cos(u), r * np.sin(u), 0.5 * np.sin(v)]
    if name == 'mobius':
        v -= 0.5
        r = 1 + v * np.cos(u / 2)
        return np.c_[r * np.cos(u), v * np.sin(u / 2), r * np.sin(u)]
    if name == 'klein':
        return klein_embedding(u, 2 * np.pi * v)
    raise ValueError(name)


def outputs(model, x):
    a = model.autoencoder
    h = a.encode(0.99 * x, x.new_full((len(x), 1), 0.99))
    z = torch.stack([m.encoder(h) for m in model.moe.experts], 1)
    f = torch.stack([m.decoder(z[:, j]) for j, m in enumerate(model.moe.experts)], 1)
    logit = model.moe.gate(h)
    g = logit.softmax(1)
    y = a.decode(f.flatten(0, 1)).unflatten(0, (len(x), len(model.moe.experts)))
    hard = y[torch.arange(len(x)), g.argmax(1)]
    soft = a.decode((f * g.unsqueeze(-1)).sum(1))
    return g, z, a.decode(h), hard, soft, y, logit


def scan(model, projection, q):
    x = torch.from_numpy(q @ projection.T)
    g, z, p1, hard, soft, all_y, logit = [
        torch.cat(blocks).numpy() for blocks in zip(*(outputs(model, v) for v in x.split(4096)))
    ]
    x = x.numpy()
    error = lambda y: np.linalg.norm(y - x, axis=1)
    result = dict(
        label=g.argmax(1),
        gate=g,
        z=z,
        base=error(p1),
        hard=error(hard),
        soft=error(soft),
        individual=np.linalg.norm(all_y - x[:, None, :], axis=2),
        native_hard=hard @ projection,
        norm=np.sqrt(np.mean(np.sum((x - x.mean(0)) ** 2, axis=1))),
    )
    return result


def ab(model, projection, angles):
    q = np.c_[np.cos(angles), np.sin(angles)]
    x = torch.from_numpy(q @ projection.T)
    g, z, p1, hard, soft, all_y, logit = outputs(model, x)
    return logit.numpy(), z.numpy(), all_y.numpy(), x.numpy()


def circle_metrics(model, pr, result):
    lab, z = result['label'], result['z'][:, :, 0]
    n = len(lab)
    angle = 2 * np.pi * (np.arange(n) + 0.5) / n
    edges = np.flatnonzero(lab != np.roll(lab, 1))
    out = []
    if len(edges) == 0:
        # The continuous scalar code must identify an antipodal pair. Locate one exactly.
        fn = lambda t: np.diff(ab(model, pr, np.array([t, t + np.pi]))[1][:, 0, 0])[0]
        r = brentq(fn, 0.0, np.pi, xtol=1e-14)
        _, codes, est, x = ab(model, pr, np.array([r, r + np.pi]))
        a, b = np.linalg.norm(est[:, 0] - x, axis=1)
        print('ANTIPODES', np.degrees(r), 'dz', abs(codes[0, 0, 0] - codes[1, 0, 0]), 'errors', a, b)
        return [dict(equal_code_deg=np.degrees(r), err_a=a, err_b=b)]
    for m, a in enumerate(edges):
        b = edges[(m + 1) % len(edges)]
        if b <= a:
            b += n
        j = lab[a]
        ids = np.arange(a, b) % n
        v = z[ids, j]
        aligned = v * np.sign(v[-1] - v[0])
        dv = np.diff(aligned)
        # Normalized maximum reversal along this entire connected arc.
        reversal = np.max(np.maximum.accumulate(aligned) - aligned) / np.ptp(v)
        fn = lambda theta: np.diff(ab(model, pr, np.array([theta]))[0][0])[0]
        r = brentq(fn, angle[a] - 2 * np.pi / n, angle[a], xtol=1e-14)
        _, _, y, x = ab(model, pr, np.array([r]))
        seam = np.linalg.norm(y[0, 0] - y[0, 1])
        err = np.linalg.norm(y[0] - x, axis=1)
        out.append(
            dict(
                expert=j,
                entry_deg=np.degrees(r) % 360,
                share=len(ids) / n,
                flips=int((dv < 0).sum()),
                flat=int((dv == 0).sum()),
                reversal=reversal,
                min_signed_derivative=dv.min() * n / (2 * np.pi),
                gap=seam,
                err_0=err[0],
                err_1=err[1],
            )
        )
    return out


def summarize(res):
    r = dict(
        n=len(res["label"]),
        radius=res["norm"],
        active=len(np.unique(res["label"])),
        maxshare=np.bincount(res["label"]).max() / len(res["label"]),
    )
    for mode in ['base', 'hard', 'soft']:
        e = res[mode]
        r[mode + '_NRMSE'] = np.sqrt((e * e).mean()) / res['norm']
        if mode != 'base':
            r[mode + '_max'] = e.max()
    for mode in ['hard', 'soft']:
        r[mode + '_q99'] = np.quantile(res[mode], 0.99)
    return r


def save(filename, rows):
    if not rows:
        return
    with (OUT / filename).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def read(filename):
    with (OUT / filename).open() as f:
        return list(csv.DictReader(f))


def main():
    records, arcs, pairs = [], [], []
    for name, k, d, width, seed in variants():
        pr = prepare(name, 1)[0].projection_matrix.astype("d")
        model = load(name, seed, k, d, width)
        result = scan(model, pr, native(name))
        row = dict(name=name, K=k, d=d, width=width, init=seed)
        row.update(summarize(result))
        records.append(row)
        print("METRIC", name, k, d, width, seed, row["hard_NRMSE"])
        if name == "circle" and d == 1:
            variant = "wide" if width != 64 else "multi" if k == 2 else "single"
            for val in circle_metrics(model, pr, result):
                (arcs if "gap" in val else pairs).append(dict(seed=seed, variant=variant, **val))
    records.sort(key=lambda r: (r['name'], r['d'], r['K'], r['width'], r['init']))
    save("all_metrics.csv", records)
    save("arcs.csv", arcs)
    save("antipodes.csv", pairs)


if __name__ == "__main__":
    main()
