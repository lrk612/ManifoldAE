"""Hold the trained model fixed and force specific expert choices."""

import numpy as np
from measure import native, load, save, scan
from manifolds.run import prepare


def evaluate(name, seed):
    model = load(name, seed)
    pr = prepare(name, 1)[0].projection_matrix.astype('d')
    res = scan(model, pr, native(name))
    norm = res['norm']
    mse = (res['individual'] / norm) ** 2
    k = mse.shape[1]
    lab = res['label']
    rms = lambda values: np.sqrt(np.mean(values))
    normal = rms(mse[np.arange(len(lab)), lab])
    oracle = rms(np.min(mse, axis=1))
    best_single = np.sqrt(mse.mean(0).min())
    other = mse.copy()
    other[np.arange(len(lab)), lab] = np.inf
    best_other = rms(np.min(other, axis=1))
    print(name, seed, 'normal/optimal/best fixed/best remaining', normal, oracle, best_single, best_other)
    for j in range(k):
        kept = lab == j
        out = dict(
            name=name,
            init=seed,
            expert=j,
            original=normal,
            oracle=oracle,
            best_fixed=best_single,
            best_alternative=best_other,
            assigned=kept.sum(),
            forced=rms(mse[:, j]),
            inside=rms(mse[kept, j]) if kept.any() else '',
            outside=rms(mse[~kept, j]) if not kept.all() else '',
        )
        yield out


if __name__ == '__main__':
    records = []
    for name in ['circle', 'sphere', 'torus', 'mobius', 'klein']:
        for seed in range(1, 4 if name == 'circle' else 2):
            records.extend(evaluate(name, seed))
            save('forced.csv', records)
