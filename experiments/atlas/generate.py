"""Compare native W1 and distance to the continuous manifold at fixed sampling noise."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from pilot import load, OUT, SHAPES, prepare
from core import phase2
from manifolds.evaluate import wasserstein_distance
from manifolds.run import SAMPLES, EVAL_SEED


def distance(name, points, divisions=128):
    """Euclidean distance in native coordinates. No training cloud is used here."""
    p = np.asarray(points, dtype=np.float64)
    if name in ('circle', 'sphere'):
        return abs(np.linalg.norm(p, axis=1) - 1)
    if name == 'torus':
        return abs(np.hypot(np.hypot(*p[:, :2].T) - 1, p[:, 2]) - .5)
    if name not in ('mobius', 'klein'):
        raise ValueError(name)

    # Fix u. Minimize analytically over the strip segment or the transverse circle.
    def squared(x, u):
        c, s = np.cos(u), np.sin(u)
        ch, sh = np.cos(u/2), np.sin(u/2)
        if name == 'mobius':
            a, b, z = x.T
            r = a*c + z*s
            v = np.clip((r-1)*ch + b*sh, -.5, .5)
            return (r-1-v*ch)**2 + (b-v*sh)**2 + (z*c-a*s)**2
        a, b, z, w = x.T
        r = a*c + b*s
        radius = np.hypot(r-2/3, z*ch+w*sh)
        return (radius-1/3)**2 + (b*c-a*s)**2 + (w*ch-z*sh)**2

    # Search every sampled local minimum on the periodic u axis, then refine.
    du = 2*np.pi/divisions
    values = squared(p, (du*np.arange(divisions))[:, None])
    i, j = np.where((values <= np.roll(values, 1, 0)) & (values <= np.roll(values, -1, 0)))
    x = p[j]
    lo, hi = (i-1)*du, (i+1)*du
    for _ in range(38):
        step = (hi-lo)/3
        left = squared(x, lo+step) < squared(x, hi-step)
        lo, hi = np.where(left, lo, lo+step), np.where(left, hi-step, hi)
    best = values.min(axis=0)
    np.minimum.at(best, j, squared(x, (lo+hi)/2))
    return np.sqrt(best)


def score(tag, name, mode, dataset, reference, generated):
    native = dataset.project_down(generated)
    # The lift is orthonormal. Add back the orthogonal residual W1 projects away.
    off = np.linalg.norm(generated - dataset.project_up(native), axis=1)
    dist = distance(name, native)
    full = np.hypot(dist, off)
    result = dict(system=name, mode=mode, w1=wasserstein_distance(reference, native),
                  support=full.mean(), support_p95=np.quantile(full, .95),
                  native_support=dist.mean(), native_support_p95=np.quantile(dist, .95),
                  off_plane=off.mean())
    print(tag, result, flush=True)
    return result


def run(args):
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(EVAL_SEED)
    noise = torch.randn((SAMPLES, 64), generator=rng).to(args.device)
    data = {name: prepare(name, 1) for name in args.names}
    # Overlap the CPU assignment problem with sampling, using two workers at most.
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {}
        for tag in args.tags:
            jobs = []
            for name in args.names:
                dataset, _, low, ts, _ = data[name]
                model = load(name, tag, args.device)
                ts = getattr(model,'switch_time',None) or ts
                for mode in ('soft', 'hard'):
                    samples, _, _ = phase2.sample(model, dataset, initial_noise=noise,
                                                 num_samples=SAMPLES, steps=100,
                                                 t_speciation=ts, hard=mode == 'hard')
                    generated = samples.cpu().numpy()
                    if not np.isfinite(generated).all():
                        raise FloatingPointError((tag, name, mode))
                    if tag == 'base' and args.check_base:
                        folder = args.check_base/name/'x64_z64'/'seed1'
                        folder /= 'MoE' if mode == 'soft' else 'MoE_hard'
                        with np.load(folder/'sampled.npz') as old:
                            np.testing.assert_array_equal(low.numpy(), old['gt_low'])
                            diff = abs(generated - old['sampled_high']).max()
                            print('base max |delta|', name, mode, diff, flush=True)
                    jobs.append(pool.submit(score, tag, name, mode, dataset, low.numpy(), generated))
            pending[tag] = jobs
        for tag, jobs in pending.items():
            rows = [job.result() for job in jobs]
            path = OUT/tag/'generation.csv'
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tags', nargs='+')
    parser.add_argument('--names', nargs='+', choices=SHAPES, default=SHAPES)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--check-base', type=Path, help='Optional log root for checking saved samples')
    run(parser.parse_args())
