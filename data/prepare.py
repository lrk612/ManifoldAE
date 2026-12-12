"""Prepare missing PDE trajectories. Run python -m data.prepare --help."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
from urllib.request import urlopen

import numpy as np
from scipy.integrate import solve_ivp
import torch
from torch.nn.functional import interpolate

from .pde import RAW, SYSTEMS


HERE = Path(__file__).resolve().parent
KS_URL = 'https://raw.githubusercontent.com/dfloryan/neural-manifold-dynamics/main/'
KS_SHA256 = {
    'ksdataBurstingBalanced.mat': 'fe72ac653be94a7e0cc5c0b1db633054b569ec8ecdff2ee1e011407515a61c91',
    'ksdataBurstingDynamics.mat': '2daa475d3e99bfb11c798e526d80e6446913bec2f56ec2341c8d8c01bd20737c',
}


def download_ks(work):
    for name, expected in KS_SHA256.items():
        path = RAW / name
        if not path.exists():
            with urlopen(KS_URL + name, timeout=120) as response:
                (work / name).write_bytes(response.read())
            path = work / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'KS checksum mismatch for {name}')
        if path.parent == work:
            path.replace(RAW / name)


def laplacian(field, dx):
    return (np.roll(field, 1, axis=0) + np.roll(field, -1, axis=0)
            + np.roll(field, 1, axis=1) + np.roll(field, -1, axis=1) - 4 * field) / dx**2


def lo_rhs(_, state):
    u, v = state.reshape(2, 100, 100)
    r2 = u**2 + v**2
    du = (1 - r2) * u + r2 * v + .1 * laplacian(u, 20 / 99)
    dv = -r2 * u + (1 - r2) * v + .1 * laplacian(v, 20 / 99)
    return np.stack((du, dv)).ravel()


def fhn_rhs(_, state):
    u, v = state.reshape(2, 128, 128)
    du = laplacian(u, 128 / 127) + u - u**3 - v
    dv = laplacian(v, 128 / 127) + .5 * (u - v)
    return np.stack((du, dv)).ravel()


def fhn_initial(seed):
    x, y = np.meshgrid(np.linspace(0, 128, 128), np.linspace(0, 128, 128))
    u = np.zeros_like(x)
    for cx, cy in np.random.RandomState(seed).rand(10, 2) * 128:
        u += np.exp(-((x - cx)**2 + (y - cy)**2))
    return np.stack((u, -.1 * u))


def integrate_fields(system, initial, count, burn=0.):
    """Integrate LO or FHN from the supplied initial field."""
    rhs = lo_rhs if system == 'lo' else fhn_rhs
    _, shape, dt = SYSTEMS[system]
    solution = solve_ivp(rhs, (0., burn + count * dt), initial.ravel(), method='RK23',
                         t_eval=burn + dt * np.arange(count), rtol=1e-3, atol=1e-6)
    if not solution.success or len(solution.t) != count:
        raise RuntimeError(solution.message)
    return solution.y.T.reshape(count, *shape)


def compile_solver(name, work):
    if not torch.cuda.is_available():
        raise RuntimeError(f'{name} data generation requires a CUDA GPU and nvcc.')
    major, minor = torch.cuda.get_device_capability()
    nvcc = os.environ.get('NVCC', 'nvcc')
    flags = ['--fmad=false'] if name == 'cylinder_lbm' else []
    binary = work / name
    subprocess.run([nvcc, '-O3', '-std=c++17', f'-arch=sm_{major}{minor}', *flags,
                    HERE / f'{name}.cu', '-o', binary], check=True)
    return binary


def cylinder_fields(binary, output, count, perturbation):
    subprocess.run([binary, output, str(count), '50000', '200', str(perturbation)], check=True)
    velocity = np.memmap(output, dtype=np.float32, mode='c', shape=(count, 2, 380, 180))
    return interpolate(torch.from_numpy(velocity), size=(200, 100), mode='bilinear',
                       align_corners=False).numpy()


def save_runs(work, name, shape, count, parameters, simulate):
    """Publish a complete array only after every trajectory succeeds."""
    destination = RAW / name
    if destination.exists():
        return
    pending = work / name
    fields = np.lib.format.open_memmap(pending, mode='w+', dtype=np.float32,
                                       shape=(count * len(parameters), *shape))
    for index, parameter in enumerate(parameters):
        print(f'{name} | run {index + 1}/{len(parameters)}', flush=True)
        trajectory = simulate(parameter)
        if trajectory.shape != (count, *shape) or not np.isfinite(trajectory).all():
            raise ValueError(f'Invalid frames for {name}')
        fields[index * count:(index + 1) * count] = trajectory
        del trajectory
    fields.flush()
    del fields
    pending.replace(destination)


def prepare(system):
    size, shape, _ = SYSTEMS[system]
    with tempfile.TemporaryDirectory(dir=RAW) as folder:
        work = Path(folder)
        if system == 'ks':
            download_ks(work)
        elif system in ('lo', 'fhn'):
            with np.load(HERE / 'initial' / 'fields.npz') as initial:
                save_runs(work, f'{system}.npy', shape, size, [initial[system]],
                          lambda x: integrate_fields(system, x, size))
            if system == 'fhn':
                save_runs(work, 'fhn_extra.npy', shape, 600, [20261207],
                          lambda seed: integrate_fields('fhn', fhn_initial(seed), 600, 100.))
                save_runs(work, 'fhn_more.npy', shape, 724, range(20261208, 20261212),
                          lambda seed: integrate_fields('fhn', fhn_initial(seed), 724, 100.))
        elif system == 'fhn_stable' and not (RAW / 'fhn_periodic.npy').exists():
            from .periodic_fhn import simulate
            solver = compile_solver('fhn_rk4', work)
            save_runs(work, 'fhn_periodic.npy', shape, size, [solver],
                      lambda binary: simulate(binary, work, size))
        elif system == 'cylinder':
            jobs = [('cylinder.npy', size, [0.]), ('cylinder_extra.npy', 300, [.01]),
                    ('cylinder_more.npy', 874, [-.014, -.007, .019, .027])]
            if all((RAW / name).exists() for name, _, _ in jobs):
                return
            solver = compile_solver('cylinder_lbm', work)
            for name, count, perturbations in jobs:
                save_runs(work, name, shape, count, perturbations,
                          lambda p: cylinder_fields(solver, work / 'velocity.bin', count, p))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('system', choices=(*SYSTEMS, 'all'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    RAW.mkdir(parents=True, exist_ok=True)
    for case in SYSTEMS if args.system == 'all' else [args.system]:
        prepare(case)
        print(f'{case}: {RAW}', flush=True)
