"""Check whether the experts agree on actual neighborhoods of the switches."""

import numpy as np
import torch
from interval import enumerate_pieces, run
from measure import load, ab, outputs, save
from manifolds.run import prepare


def check(seed):
    pr = prepare('circle', 1)[0].projection_matrix.astype('d')
    model = load('circle', seed)
    blocks = list(enumerate_pieces(model, pr))
    seams = [a for i, (a, b, k, z, s) in enumerate(blocks) if k != blocks[i - 1][2]]
    for r in seams:
        # A diagnostic threshold in fractions of unit radius. Never used in training.
        step = 2 * np.pi / 65536
        shifts = np.arange(-32768, 32769)
        theta = r + step * shifts
        logit, z, y, x = [
            np.concatenate(chunks)
            for chunks in zip(*(ab(model, pr, arr) for arr in np.array_split(theta, 16)))
        ]
        errors = np.linalg.norm(y - x[:, None, :], axis=-1)
        max_error = errors.max(1)
        i = 32768
        anchor = torch.from_numpy(x[i : i + 1])
        g, z, _, _, soft, _, _ = outputs(model, anchor)
        assert abs(g[0, 0] - 0.5) < 1e-9
        y_mean = (y[i, 0] + y[i, 1]) / 2
        np.testing.assert_allclose(soft.numpy()[0], y_mean, rtol=0, atol=1e-9)
        # Feature mixing is a control only. Soft averages decoded observations.
        features = [expert.decoder(z[:, k]) for k, expert in enumerate(model.moe.experts)]
        feature = model.autoencoder.decode((g.unsqueeze(-1) * torch.stack(features, dim=1)).sum(1))
        row = dict(
            seed=seed,
            boundary_deg=np.degrees(r),
            err_0=errors[i, 0],
            err_1=errors[i, 1],
            gap=np.linalg.norm(y[i, 0] - y[i, 1]),
            feature_err=np.linalg.norm(feature.numpy()[0] - x[i]),
            soft_err=np.linalg.norm(soft.numpy()[0] - x[i]),
            output_avg_err=np.linalg.norm(y_mean - x[i]),
        )
        midpoint_sq = (row['err_0'] ** 2 + row['err_1'] ** 2) / 2 - row['gap'] ** 2 / 4
        np.testing.assert_allclose(row['soft_err'] ** 2, midpoint_sq, rtol=0, atol=1e-10)
        for threshold, key in [(0.05, '05'), (0.1, '10')]:
            if max_error[i] > threshold:
                row['left_deg_' + key] = row['right_deg_' + key] = row['total_deg_' + key] = 0.0
                row['flips_' + key] = '-'
                continue
            l = h = i
            while l > 0 and max_error[l - 1] <= threshold:
                l -= 1
            while h < len(shifts) - 1 and max_error[h + 1] <= threshold:
                h += 1
            assert l > 0 and h < len(shifts) - 1
            dv = np.diff(z[l : h + 1, :, 0], axis=0)
            row['left_deg_' + key] = np.degrees(step * (i - l))
            row['right_deg_' + key] = np.degrees(step * (h - i))
            row['total_deg_' + key] = np.degrees(step * (h - l))
            row['flips_' + key] = np.sum(np.sign(dv[:-1]) != np.sign(dv[1:]))
        print('SWITCH', row, flush=True)
        yield row


if __name__ == '__main__':
    results = []
    for seed in range(1, 4):
        run(seed)
        results.extend(check(seed))
        save('overlap.csv', results)
