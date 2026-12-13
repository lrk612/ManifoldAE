"""Area-weighted local Jacobian diagnostics on orientable surfaces."""
import sys
import torch
import numpy as np
import folds as f


def jacobian(uv):
    # An oriented orthonormal frame in the native surface, independent of lengths.
    u, v = uv.T
    a = u * f.tau
    b = (v - 0.5) * np.pi if f.shape == 'sphere' else v * f.tau
    e1 = np.c_[-np.sin(a), np.cos(a), np.zeros(len(a))]
    e2 = np.c_[-np.cos(a) * np.sin(b), -np.sin(a) * np.sin(b), np.cos(b)]
    frame = np.stack((e1, e2), 1)
    x = torch.from_numpy(f.native(uv)).requires_grad_(True)
    with torch.enable_grad():
        h = f.model.autoencoder.encode(
            0.99 * (x @ torch.from_numpy(f.pr.T)), x.new_full((len(x), 1), 0.99)
        )
        k = f.model.moe.gate(h).argmax(-1)
        z = torch.stack([e.encoder(h) for e in f.model.moe.experts], 1)[torch.arange(len(x)), k]
        df = torch.stack(
            [torch.autograd.grad(z[:, i].sum(), x, retain_graph=i == 0)[0] for i in range(2)], 1
        ).numpy()
    jac = df @ frame.transpose(0, 2, 1)
    det = np.linalg.det(jac)
    sv = np.linalg.svd(jac, compute_uv=False)
    return np.c_[k.numpy(), det, sv]


def scan(n, name):
    f.load(name)
    v = (np.arange(n) + 0.5) / n
    uv = np.stack(np.meshgrid(v, v, indexing='ij'), -1).reshape(-1, 2)
    area = np.ones(len(uv))
    if name == 'sphere':
        uv[:, 1] = np.arcsin(2 * uv[:, 1] - 1) / np.pi + 0.5
    if name == 'torus':
        area += 0.5 * np.cos(uv[:, 1] * f.tau)
    out = np.concatenate([jacobian(b) for b in np.array_split(uv, (len(uv) + 2047) // 2048)])
    rows = []
    for k in np.unique(out[:, 0]).astype(int):
        idx = out[:, 0] == k
        pos = idx & (out[:, 1] > 0)
        neg = idx & (out[:, 1] < 0)
        rare = pos if area[pos].sum() < area[neg].sum() else neg
        row = dict(
            system=name,
            grid=n,
            expert=k,
            count=idx.sum(),
            positive=pos.sum(),
            negative=neg.sum(),
            area_share=area[idx].sum() / area.sum(),
            minority_surface_share=area[rare].sum() / area.sum(),
            min_singular_value=out[idx, 3].min(),
            median_condition=np.median(out[idx, 2] / out[idx, 3]),
        )
        if rare.any():
            np.savetxt(
                f.OUT / f'{name}_{n}_minority_{k}.csv',
                np.c_[uv[rare], out[rare]],
                delimiter=',',
                header='u,v,k,det,sigma_max,sigma_min',
                comments='',
            )
        rows.append(row)
        print(row)
    return rows


if __name__ == '__main__':
    n = int(sys.argv[1])
    rows = scan(n, 'sphere') + scan(n, 'torus')
    f.save(f.OUT / f'orientation_{n}.csv', rows)
