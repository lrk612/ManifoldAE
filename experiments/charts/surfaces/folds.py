"""Fold and boundary checks on the four clean surfaces at t=0.99 in float64."""
from pathlib import Path
import csv
import os
import sys
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, breadth_first_order
from scipy.optimize import root

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / 'out'
LOG = Path(os.environ.get('MANIFOLDAE_LOG', ROOT / 'log')).expanduser()
sys.path.insert(0, str(ROOT))
from core.model import MoE_BottleneckNet
from manifolds.datasets import ManifoldDataset, klein_embedding

torch.set_grad_enabled(False)
torch.set_num_threads(1)
tau = 2 * np.pi


def load(name):
    global model, pr, shape
    shape = name
    ds = ManifoldDataset(name, n_steps=5000, high_dim=64, seed=1, noise=0.0)
    pr = ds.projection_matrix.astype('d')
    OUT.mkdir(exist_ok=True)
    ckpt = LOG / name / 'x64_z64' / 'seed1' / 'MoE' / 'model.pth'
    if not ckpt.is_file():
        raise FileNotFoundError(
            f'Missing {ckpt}. Train with python -m manifolds.run {name} --seed 1.'
        )
    model = MoE_BottleneckNet(64, intrinsic_dim=2, n_experts=4)
    model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
    model.double().eval()


def native(uv):
    # u and v are unit-interval parameters, with u seams untwisted in the cover.
    u, v = uv.T
    u = u * tau
    if shape == 'sphere':
        v = np.pi * (v - 0.5)
        return np.c_[np.cos(u) * np.cos(v), np.sin(u) * np.cos(v), np.sin(v)]
    if shape == 'torus':
        r = 1 + 0.5 * np.cos(tau * v)
        return np.c_[r * np.cos(u), r * np.sin(u), 0.5 * np.sin(tau * v)]
    if shape == 'klein':
        return klein_embedding(u, tau * v)
    v = v - 0.5
    r = 1 + v * np.cos(u / 2)
    return np.c_[r * np.cos(u), v * np.sin(u / 2), r * np.sin(u)]


def latent(uv):
    x = torch.from_numpy(native(uv) @ pr.T)
    return model.autoencoder.encode(0.99 * x, x.new_full((len(x), 1), 0.99))


def encode(uv, k):
    return model.moe.experts[k].encoder(latent(uv)).numpy()


def logits(uv):
    return model.moe.gate(latent(uv)).numpy()


def decoded(h, k):
    return model.autoencoder.decode(model.moe.experts[k](h)[0]).numpy()


def grid(n):
    p = (np.arange(n) + 0.5) / n
    uv = np.stack(np.meshgrid(p, p, indexing='ij'), -1).reshape(-1, 2)
    # Positive u,v edges, with the analytic seam identifications.
    ids = np.arange(n * n).reshape(n, n)
    right = np.roll(ids, -1, axis=0)
    if shape in ('mobius', 'klein'):
        right[-1] = ids[0, ::-1]
    up = np.roll(ids, -1, axis=1)
    if shape in ('sphere', 'mobius'):
        up[:, -1] = ids[:, -1]
    src = np.repeat(ids.ravel(), 2)
    dst = np.stack((right, up), axis=-1).ravel()
    x = native(uv)
    labels = []
    weights = []
    coords = []
    for b in np.array_split(uv, int(np.ceil(len(uv) / 4096))):
        h = latent(b)
        w = model.moe.gate(h).softmax(1)
        k = w.argmax(1)
        z = torch.stack([m.encoder(h) for m in model.moe.experts], dim=1)
        labels.append(k.numpy())
        weights.append(w.max(1).values.numpy())
        coords.append(z[torch.arange(len(b)), k].numpy())
    labels, weights, coords = map(np.concatenate, (labels, weights, coords))
    good = labels[src] == labels[dst]
    mat = csr_matrix((np.ones(good.sum(), np.uint8), (src[good], dst[good])), shape=(n * n, n * n))
    count, component = connected_components(mat, directed=False)
    print(
        'GRID',
        shape,
        n,
        np.bincount(labels, minlength=4),
        count,
        sorted(np.bincount(component), reverse=True)[:15],
    )
    return uv, x, labels, weights, coords, mat, component, src[~good], dst[~good]


def adjacent(a, b):
    # Continue parameter b near parameter a across the u or v seam.
    q = b.copy()
    wrap = np.rint(q[:, 0] - a[:, 0])
    q[:, 0] -= wrap
    if shape in ('mobius', 'klein'):
        mask = abs(wrap) == 1
        q[mask, 1] = 1 - q[mask, 1]
    if shape in ('torus', 'klein'):
        q[:, 1] -= np.rint(q[:, 1] - a[:, 1])
    return q


def candidates(x, z, ids):
    tree = cKDTree(z[ids])
    d, idx = tree.query(z[ids], k=min(len(ids), 24))
    a, b = ids[:, None], ids[idx[:, 1:]]
    dist = np.linalg.norm(x[a] - x[b], axis=-1)
    # Select nearest codes having large physical distances, avoiding duplicate starts.
    score = dist / (1e-10 + d[:, 1:])
    rows = np.arange(len(ids))
    choices = score.argmax(1)
    out = np.c_[ids, b[rows, choices]]
    rank = np.argsort(-score[rows, choices])
    return out[rank[:1200]]


def find_root(pair, uv, x, k, n):
    # Refine the second point, keeping the first fixed.
    a, b = pair.T
    q = uv[b].copy()
    target = encode(uv[a], k)
    eps = 1.0e-7
    for _ in range(10):
        f = encode(q, k)
        du = (encode(q + [eps, 0.0], k) - f) / eps
        dv = (encode(q + [0.0, eps], k) - f) / eps
        jac = np.stack([du, dv], -1)
        step = np.einsum('bij,bj->bi', np.linalg.pinv(jac), target - f)
        q += np.clip(step, -0.75 / n, 0.75 / n)
    g = model.moe.gate(latent(np.vstack([uv[a], q]))).softmax(1).numpy()
    conf = np.minimum(*np.split(g[:, k], 2))
    dx = np.linalg.norm(x[a] - native(q), axis=1)
    dz = np.linalg.norm(encode(q, k) - target, axis=1)
    ok = (np.linalg.norm(q - uv[b], axis=1) < 2 / n) & (dx > 1.0e-4) & (dz < 1e-9) & (conf > 0.50)
    if shape in ('sphere', 'mobius'):
        ok &= (q[:, 1] > 0) & (q[:, 1] < 1)
    return [(a[i], b[i], q[i], dx[i], conf[i]) for i in np.argsort(-dx) if ok[i]]


def path_conf(mat, uv, aa, bb, q, k, weights, store):
    # Validate a continuous candidate path by densely checking each segment on the grid.
    # verify.py then bounds logit margins along the full path.
    limits = [0.99, 0.90, 0.65, 0.50, 0.0]
    for p in limits:
        if min(weights[aa], weights[bb]) <= p:
            continue
        graph = mat.multiply((weights > p)[:, None]).multiply((weights > p)[None, :]).tocsr()
        graph.eliminate_zeros()
        _, pred = breadth_first_order(graph, aa, directed=False)
        if pred[bb] < 0:
            continue
        path = [bb]
        while path[-1] != aa:
            path.append(pred[path[-1]])
        nodes = np.vstack([uv[path[::-1]], q])
        starts = nodes[:-1]
        ends = adjacent(starts, nodes[1:])
        points = (
            starts[:, None] + np.linspace(0, 1, 33)[None, :, None] * (ends - starts)[:, None]
        ).reshape(-1, 2)
        probs = []
        for chunk in np.array_split(points, int(np.ceil(len(points) / 4096))):
            probs.extend(model.moe.gate(latent(chunk)).softmax(1)[:, k].numpy())
        if min(probs) > 0.50:
            np.savetxt(
                store,
                np.c_[starts, ends],
                delimiter=',',
                header='u_start,v_start,u_end,v_end',
                comments='',
            )
            return len(starts), float(min(probs))
    return None


def folds(n, arr):
    uv, x, labels, w, z, mat, comp, *_ = arr
    rows = []
    for j in np.argsort(-np.bincount(comp)):
        ids = np.where(comp == j)[0]
        if len(ids) < 128:
            continue
        k = labels[ids[0]]
        pairs = candidates(x, z, ids)
        roots = find_root(pairs, uv, x, k, n)
        print('CANDIDATE', shape, k, len(ids), len(roots), [round(r[3], 5) for r in roots[:5]])
        for i, (a, b, q, dx, confidence) in enumerate(roots):
            if i >= 50:
                break
            target = z[a]
            r = root(lambda v: encode(v[None], k)[0] - target, q, tol=1e-12)
            pts = np.array([uv[a], r.x])
            h = latent(pts)
            code = model.moe.experts[k].encoder(h).numpy()
            dz = np.linalg.norm(code[0] - code[1])
            if dz > 1.0e-10 or np.linalg.norm(r.x - q) > 1.0e-7:
                continue
            conf = model.moe.gate(h).softmax(1).numpy()[:, k]
            fname = OUT / f'{shape}_{n}_component{j}_path.csv'
            path = path_conf(mat, uv, a, b, r.x, k, w, fname)
            if path is None:
                continue
            x0 = native(pts)
            x64 = x0 @ pr.T
            y = decoded(h, k)
            errs = np.linalg.norm(y - x64, axis=1)
            row = dict(
                system=shape,
                grid=n,
                expert=k,
                component=j,
                nodes=len(ids),
                u1=pts[0, 0],
                v1=pts[0, 1],
                u2=pts[1, 0],
                v2=pts[1, 1],
                z1=code[0, 0],
                z2=code[0, 1],
                g1=conf[0],
                g2=conf[1],
                dx=np.linalg.norm(x64[0] - x64[1]),
                dz=dz,
                dy=np.linalg.norm(y[0] - y[1]),
                error1=errs[0],
                error2=errs[1],
                path_edges=path[0],
                path_min_gate=path[1],
            )
            print('FOLD', row)
            rows.append(row)
            break
    return rows


def save(p, rows):
    with open(p, 'w', newline='') as f:
        if not rows:
            return
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    n = int(sys.argv[1])
    for name in sys.argv[2:]:
        load(name)
        arr = grid(n)
        save(OUT / f'{name}_{n}_folds.csv', folds(n, arr))
