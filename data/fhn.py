"""Periodic FHN: freely evolving four-core spiral pattern on the periodic square."""

import subprocess

import numpy as np
from scipy.optimize import minimize_scalar


FRAME_SHAPE = (2, 128, 128)
FRAME_DT = 0.1
SOLVER_DT = 0.05


def initial_state(seed=1):
    # 两个变量沿正交方向初始化，加入非对称扰动。积分中不再施加任何约束。
    s = np.cos(2 * np.pi * (np.arange(128) + .5) / 128)
    state = np.stack(np.broadcast_arrays(s[:, None], s[None, :]))
    return state + .01 * np.random.default_rng(seed).standard_normal(FRAME_SHAPE)


def pattern_metrics(frames):
    """Check two-dimensional gradients and whether rigid translation explains the dynamics."""
    x = np.asarray(frames, dtype=np.float64)
    dx = 128 / 127
    k = 2j * np.pi * np.fft.fftfreq(128, d=dx)
    spectrum = np.fft.fft2(x)
    grad = np.stack([np.fft.ifft2(spectrum * w).real for w in (k[:, None], k)], axis=-1)
    grad = grad.reshape(len(x), -1, 2)
    # 一个方向的平面波（含斜行波）在次方向几乎没有梯度能量。
    gram = grad.transpose(0, 2, 1) @ grad
    eig = np.linalg.eigvalsh(gram.sum(0))
    weak = eig[0] / max(eig.sum(), 1e-20)

    # 用原始五点差分求 PDE 右端。每帧拟合两个通道共用的最佳平移速度。
    lap = sum(np.roll(x, shift, axis=axis) - x for shift in (-1, 1) for axis in (-2, -1)) / dx**2
    u, v = x[:, 0], x[:, 1]
    rate = (lap + np.stack([u - u**3 - v, .5 * (u - v)], axis=1)).reshape(len(x), -1, 1)
    velocity = np.linalg.pinv(gram) @ (grad.transpose(0, 2, 1) @ rate)
    residual = np.linalg.norm(rate - grad @ velocity) / max(np.linalg.norm(rate), 1e-20)
    # 沿每个网格单元的四条边累加相位增量，分别计数正、负绕数。
    z = u + 1j * v
    a, b = [np.angle(np.roll(z, -1, axis=i) * z.conj()) for i in (1, 2)]
    turn = a + np.roll(b, -1, axis=1) - np.roll(a, -1, axis=2) - b
    cores = np.stack([(sign * turn > np.pi).sum((1, 2)) for sign in (1, -1)], axis=1)
    return float(weak), float(residual), cores


def verify_pattern(states, period):
    span = int(np.ceil(period / FRAME_DT))
    offsets = np.arange(12) * span // 12
    starts = np.array([0, (len(states)-span)//2, len(states)-span])
    fields = states[(starts[:, None]+offsets).ravel()]
    weak, residual, cores = pattern_metrics(fields)
    if not (weak > .1 and residual > .5 and np.all(cores == 2)):
        raise ValueError(f'Expected four non-translating spiral cores: {weak}, {residual}, {cores}')
    print(f'Weak gradient share={weak:.6f}, translation fit residual={residual:.6f}, '
          f'core counts=2+2 in {len(fields)} frames')


def integrate(binary, initial, prefix, burn, count, step):
    snapshots = prefix.with_suffix(".raw")
    endpoint = prefix.with_suffix(".bin")
    subprocess.run(
        [binary, initial, snapshots, endpoint, str(step), str(round(burn / step)),
         str(count), str(round(FRAME_DT / step))], check=True,
    )
    states = np.memmap(snapshots, dtype=np.float32, mode="r", shape=(count, *FRAME_SHAPE))
    return states, endpoint


def relative_error(base, target, scale):
    return np.sqrt(np.mean((base - target) ** 2, axis=(1, 2, 3))) / scale


def interpolate_frames(states, times):
    indices = np.floor(times).astype(int)
    fraction = (times - indices).reshape(-1, 1, 1, 1)
    p0, p1, p2, p3 = (states[indices + offset].astype(np.float64) for offset in (-1, 0, 1, 2))
    return p1 + 0.5 * fraction * (p2 - p0 + fraction * (
        2 * p0 - 5 * p1 + 4 * p2 - p3 + fraction * (-p0 + 3 * p1 - 3 * p2 + p3)
    ))


def verify_cycle(states):
    # Estimate the period from the first cycle and verify unseen phase anchors
    # throughout the chronological record, including the far end of the test block.
    anchors = np.arange(6, 145, 12)
    base = states[anchors].astype(np.float64)
    scale = float(np.sqrt(np.mean((base - base.mean(axis=0)) ** 2)))
    if not np.isfinite(scale) or scale < 0.1:
        raise ValueError(f"Expected a nonstationary cycle, found phase RMS {scale}")

    lag_grid = np.arange(80, 210, 2)
    lag = min(lag_grid, key=lambda n: relative_error(base, states[anchors + n], scale).mean())

    def period_objective(period):
        estimate = interpolate_frames(states, anchors + period / FRAME_DT)
        return np.mean(relative_error(base, estimate, scale) ** 2)

    period_fit = minimize_scalar(
        period_objective, bounds=((lag - 2) * FRAME_DT, (lag + 2) * FRAME_DT),
        method="bounded", options={"xatol": 1e-10},
    )
    period = float(period_fit.x)
    repeats = (1, 2, 3, int((len(states) - anchors[-1] - 3) * FRAME_DT / period))
    results = {}
    for repetition in repeats:
        shift = repetition * period / FRAME_DT
        last = int(len(states) - anchors[-1] - shift - 3)
        windows = np.unique(np.r_[0, last // 2, last])
        indices = np.concatenate([anchors + offset for offset in windows])
        estimate = interpolate_frames(states, indices + shift)
        errors = relative_error(states[indices].astype(np.float64), estimate, scale)
        results[repetition] = {"mean": float(errors.mean()), "max": float(errors.max())}
    if not period_fit.success or any(row["max"] > 0.002 for row in results.values()):
        raise ValueError(f"Whole-field recurrence failed for T={period}: {results}")
    return period, scale, results


def simulate(binary, work, count):
    initial = work / "initial.bin"
    initial_state().tofile(initial)
    # Keep full precision for the independent half-step integration.
    _, converged = integrate(binary, initial, work / "warmup", 4200., 1, SOLVER_DT)
    states, _ = integrate(binary, converged, work / "production", 0, count, SOLVER_DT)
    period, scale, _ = verify_cycle(states)
    check_count = int(3 * period / FRAME_DT) + 1
    refined, _ = integrate(binary, converged, work / "refined", 0, check_count, SOLVER_DT / 2)
    error = float(relative_error(states[:check_count].astype(np.float64), refined, scale).max())
    if error > .0002:
        raise ValueError(f"Step-halving max relative RMS {error} exceeds tolerance")
    verify_pattern(states, period)
    print(f"FHN period={period:.8f}, step-halving max relative RMS={error:.6g}")
    return states
