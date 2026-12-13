"""Measure hard-decoder jumps at boundaries crossed by parameter grid edges."""
import sys
import numpy as np
import folds as f


def gaps(arr):
    uv, x, labels, *_, src, dst = arr
    if not len(src):
        return np.empty((0, 10))
    left = uv[src].copy()
    right = f.adjacent(left, uv[dst])
    a = labels[src]
    b = labels[dst]
    for _ in range(32):
        mid = (left + right) / 2
        keep = f.logits(mid).argmax(1) == a
        left[keep] = mid[keep]
        right[~keep] = mid[~keep]
    assert np.all(f.logits(left).argmax(1) == a)
    c = f.logits(right).argmax(1)
    assert np.all(c != a)
    p = (left + right) / 2
    h = f.latent(p)
    y = np.stack([f.decoded(h, j) for j in range(4)], 1)
    idx = np.arange(len(p))
    r = f.native(p) @ f.pr.T
    gap = np.linalg.norm(y[idx, a] - y[idx, c], axis=1)
    err_a = np.linalg.norm(y[idx, a] - r, axis=1)
    err_c = np.linalg.norm(y[idx, c] - r, axis=1)
    gate = f.model.moe.gate(h).softmax(1).numpy()
    soft = (y * gate[..., None]).sum(1)
    err_s = np.linalg.norm(soft - r, axis=1)
    precision = np.linalg.norm(f.native(left) - f.native(right), axis=1)
    rows = np.c_[p, a, c, b, precision, gap, err_a, err_c, err_s]
    return rows


def run(name, n):
    f.load(name)
    rows = gaps(f.grid(n))
    np.savetxt(
        f.OUT / f'{name}_{n}_seams.csv',
        rows,
        delimiter=',',
        header='u,v,expert_a,expert_b,end_expert,bisection_width,gap,error_a,error_b,error_soft',
        comments='',
    )
    g = rows[:, 6]
    if not len(g):
        return dict(
            system=name,
            grid=n,
            edges=0,
            third_intervenes=0,
            width_max=None,
            gap_median=None,
            gap_p95=None,
            gap_max=None,
            median_side_error=None,
            median_soft_error=None,
        )
    return dict(
        system=name,
        grid=n,
        edges=len(rows),
        third_intervenes=(rows[:, 3] != rows[:, 4]).sum(),
        width_max=rows[:, 5].max(),
        gap_median=np.median(g),
        gap_p95=np.quantile(g, 0.95),
        gap_max=g.max(),
        median_side_error=np.median(rows[:, 7:9]),
        median_soft_error=np.median(rows[:, 9]),
    )


if __name__ == '__main__':
    rows = []
    for name in sys.argv[2:]:
        item = run(name, int(sys.argv[1]))
        rows.append(item)
        print(item)
    f.save(f.OUT / f'seam_summary_{sys.argv[1]}.csv', rows)
