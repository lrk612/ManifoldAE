"""For fixed t, find switches and extrema across the ReLU pieces of each routed coordinate."""

from pathlib import Path
import csv, sys
import numpy as np
from scipy.optimize import brentq
import torch

directory = Path(__file__).resolve().parent
here = directory / 'out'
sys.path[:0] = [str(directory.parents[2]), str(directory.parent / 'manifolds')]
from interval import enumerate_pieces, basis
from core.model import MoE_BottleneckNet

torch.set_grad_enabled(False)
torch.set_num_threads(1)
p = np.arange(24) * np.pi / 12
pr = np.sqrt(2) * np.stack([-np.sin(p), np.cos(p)], 1)
period = 2 * np.pi


def diagnose(kind, k, seed):
    closed = kind == 'closed'
    end = period if closed else period * 0.75
    model = MoE_BottleneckNet(24, intrinsic_dim=1, n_experts=k)
    model.load_state_dict(
        torch.load(here / kind / f'k{k}_s{seed}.pth', map_location='cpu', weights_only=True)
    )
    model.eval().double()
    blocks = [(a, min(b, end), l, z, s) for a, b, l, z, s in enumerate_pieces(model, pr) if a < end]

    def latent(t):
        x = torch.from_numpy(np.atleast_2d(t).reshape(-1, 1))
        windows = torch.cat((x.cos(), x.sin()), 1) @ torch.from_numpy(pr.T)
        h = model.autoencoder.encode(0.99 * windows, torch.full_like(x, 0.99))
        return h, torch.cat([e.encoder(h) for e in model.moe.experts], 1)

    t = np.array([0.5 * (a + b) for a, b, *_ in blocks])
    h, z = latent(t)
    pred = np.stack([latent_mat @ basis(m) for m, (_, _, _, latent_mat, _) in zip(t, blocks)])
    np.testing.assert_allclose(pred, z.numpy(), atol=1e-10)
    np.testing.assert_array_equal(model.moe.gate(h).argmax(1).numpy(), [i[2] for i in blocks])
    regions = []
    for a, b, label, z, _ in blocks:
        if not regions or regions[-1][0] != label:
            regions.append((label, []))
        regions[-1][1].append((a, b, z[label]))
    if closed and len(regions) > 1 and regions[-1][0] == regions[0][0]:
        regions[0] = (regions[0][0], regions[-1][1] + regions[0][1])
        regions.pop()
    for i, (label, group) in enumerate(regions):
        slopes = []
        for a, b, (A, B, C) in group:
            r = np.arctan2(-A, B) % np.pi
            for u in (a, b, r, r + np.pi):
                if a <= u <= b:
                    slopes.append(-A * np.sin(u) + B * np.cos(u))
        entry = group[0][0]
        gap = None
        if (i or closed) and len(regions) > 1:
            h, _ = latent(entry)
            y = model.autoencoder.decode(model.moe.expert_outputs(h)[0][0])
            gap = (y[0] - y[1]).square().mean().sqrt().item()
        yield dict(
            name=kind,
            K=k,
            seed=seed,
            region=i,
            expert=label,
            entry_deg=np.degrees(entry),
            width_deg=np.degrees(sum(b - a for a, b, _ in group)),
            slope_min=min(slopes),
            slope_max=max(slopes),
            monotone=min(slopes) > 0 or max(slopes) < 0,
            jump=gap,
        )
    if closed and k == 1:

        def delta(u):
            z = latent([u, u + np.pi])[1]
            return (z[0] - z[1]).item()

        u = brentq(delta, 0, np.pi, xtol=1e-15)
        print('Antipodal pair in degrees', np.degrees(u), np.degrees(u) + 180, 'code gap', abs(delta(u)))


def summarize():
    parts, rows = [], []
    for name in ('closed', 'open'):
        for k, seed in ((1, 1), (2, 1), (2, 2), (2, 3)):
            with np.load(here / name / f'score_k{k}_s{seed}.npz') as f:
                err, top = f['err'].astype(float), f['top']
            regions = list(diagnose(name, k, seed))
            parts.extend(regions)
            jumps = [r['jump'] for r in regions if r['jump'] is not None]
            rows.append(
                dict(
                    name=name,
                    K=k,
                    d=1,
                    init=seed,
                    n=len(err),
                    shares=' '.join(f'{v:.6f}' for v in np.bincount(top, minlength=k) / len(top)),
                    regions=len(regions),
                    monotone=all(p['monotone'] for p in regions),
                    full_rmse=np.mean(err**2) ** 0.5,
                    worst_rmse=err.max(),
                    max_jump=max(jumps) if jumps else None,
                )
            )
    for filename, data in [('sine_metrics.csv', rows), ('regions.csv', parts)]:
        with (here / filename).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)


if __name__ == '__main__':
    summarize()
