"""Integrate a closed FHN cycle using the original spatial equations and grid."""

import subprocess

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar


FRAME_SHAPE = (2, 128, 128)
FRAME_DT = 0.1
SOLVER_DT = 0.05


def traveling_wave_initial_state():
    # Initialize one full phase turn along the periodic row direction. The PDE
    # then evolves freely from this field, including the deterministic perturbations.
    def reaction(_, state):
        u, v = state
        return u - u**3 - v, 0.5 * (u - v)

    def ascending_crossing(_, state):
        return state[0]

    ascending_crossing.direction = 1
    oscillator = solve_ivp(
        reaction, (0.0, 480.0), (0.2, 0.0), method="DOP853",
        rtol=1e-12, atol=1e-13, events=ascending_crossing, dense_output=True,
    )
    start, end = oscillator.t_events[0][-2:]
    row, col = np.indices(FRAME_SHAPE[1:])
    phase = (row / 128 + 0.04 * np.sin(2 * np.pi * col / 128)) % 1.0
    field = oscillator.sol((start + phase * (end - start)).ravel()).reshape(FRAME_SHAPE)
    return field + 0.01 * np.random.default_rng(1).standard_normal(FRAME_SHAPE)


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
    traveling_wave_initial_state().tofile(initial)
    # Keep full precision for the independent half-step integration.
    _, converged = integrate(binary, initial, work / "warmup", 4200., 1, SOLVER_DT)
    states, _ = integrate(binary, converged, work / "production", 0, count, SOLVER_DT)
    period, scale, _ = verify_cycle(states)
    check_count = int(3 * period / FRAME_DT) + 1
    refined, _ = integrate(binary, converged, work / "refined", 0, check_count, SOLVER_DT / 2)
    error = float(relative_error(states[:check_count].astype(np.float64), refined, scale).max())
    if error > .0002:
        raise ValueError(f"Step-halving max relative RMS {error} exceeds tolerance")
    phase_fields = states[:round(period / FRAME_DT):4].astype(np.float64)
    spatial = np.sqrt(np.mean(np.var(phase_fields, axis=(2, 3)), axis=0))
    if spatial.min() < .1:
        raise ValueError(f"Traveling wave became spatially homogeneous: {spatial}")
    print(f"FHN period={period:.6g}  step-halving max relative RMS={error:.6g}")
    return states
