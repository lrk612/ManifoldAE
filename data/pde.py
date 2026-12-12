"""Load native fields and construct a pool of 4,096 training snapshots."""

from pathlib import Path

import numpy as np
from scipy.io import loadmat
import torch


RAW = Path(__file__).resolve().parent / 'raw'
TRAIN_COUNT = 4096
# Primary trajectory length, field shape, interval between saved frames.
SYSTEMS = {
    'lo': (10000, (2, 100, 100), .02),
    'ks': (6565, (1, 64), .05),
    'fhn': (1000, (2, 128, 128), .1),
    'fhn_stable': (5632, (2, 128, 128), .1),
    'cylinder': (500, (2, 200, 100), 200.),
}


def _read(path, shape):
    if not path.is_file():
        raise FileNotFoundError(f'{path} is missing. See data/README.md for the preparation command.')
    if path.suffix == '.mat':
        fields = loadmat(path, variable_names=('udata',))['udata'].T[:, None, :]
    else:
        fields = np.load(path, mmap_mode='c', allow_pickle=False)
    if fields.shape != shape:
        raise ValueError(f'{path}: expected {shape}, got {fields.shape}')
    return torch.from_numpy(np.asarray(fields, dtype=np.float32, order='C')).flatten(1)


def _ks_snapshots(train, dt):
    path = RAW / 'ksdataBurstingDynamics.mat'
    fields = loadmat(path, variable_names=('udata', 't'))
    times = fields['t'].reshape(-1, 21)
    if not np.allclose(np.diff(times, axis=1), dt):
        raise ValueError(f'Expected 21-frame KS trajectories with time step {dt}.')
    # Perturbed runs start every third frame and integrate for 1.5 time units.
    # Keep the complete integration interval within the original training split.
    eligible = np.count_nonzero(3 * np.arange(len(times)) + round(1.5 / dt) < len(train))
    values = fields['udata'].T.reshape(len(times), 21, train.shape[1])[:eligible]
    rng = torch.Generator().manual_seed(1)
    runs = torch.randperm(eligible, generator=rng)[:TRAIN_COUNT - len(train)]
    indices = torch.randint(21, (len(runs),), generator=rng)
    extra = torch.as_tensor(values[runs.numpy(), indices.numpy()], dtype=torch.float32)
    return torch.cat((train, extra))


def _expanded_snapshots(system, train, shape):
    extra = _read(RAW / f'{system}_extra.npy', (len(train), *shape))
    length = (TRAIN_COUNT - 2 * len(train)) // 4
    other = _read(RAW / f'{system}_more.npy', (4 * length, *shape))
    # Place complete 100-frame blocks before the shorter trailing blocks.
    full = length // 100 * 100
    runs = other.reshape(4, length, -1)
    return torch.cat((train, extra, runs[:, :full].flatten(0, 1), runs[:, full:].flatten(0, 1)))


def load_data(system, device='cpu'):
    """Return flattened native fields. Only diffusion_train is used for fitting."""
    length, shape, dt = SYSTEMS[system]
    filename = {'ks': 'ksdataBurstingBalanced.mat', 'fhn_stable': 'fhn_periodic.npy'}
    source = RAW / filename.get(system, f'{system}.npy')
    values = _read(source, (length, *shape))
    a, b = (4096, 4608) if system == 'fhn_stable' else (int(.6 * length), int(.8 * length))
    ranges = {'train': (0, a), 'val': (a, b), 'test': (b, length)}
    train = values[:a]
    if system == 'lo':
        frames = train[torch.arange(TRAIN_COUNT) * (len(train) - 1) // (TRAIN_COUNT - 1)]
        description = 'Evenly spaced frames from the training prefix'
    elif system == 'ks':
        frames = _ks_snapshots(train, dt)
        description = '3,939 original training frames + 157 training-only perturbations'
    elif system in ('cylinder', 'fhn'):
        frames = _expanded_snapshots(system, train, shape)
        description = f'Training prefix + {system}_extra.npy + {system}_more.npy'
    else:
        frames = train
        description = 'First 4,096 frames after the periodic warmup'
    if len(frames) != TRAIN_COUNT or not all(torch.isfinite(x).all() for x in frames.split(128)):
        raise ValueError(f'Expected {TRAIN_COUNT} finite training frames for {system}.')
    channels = {'ks': ('u',), 'cylinder': ('u_x', 'u_y')}
    data = {name: values[start:stop].unsqueeze(0).to(device) for name, (start, stop) in ranges.items()}
    data.update(field_shape=shape, channels=channels.get(system, ('u', 'v')), dt=dt,
                split_ranges=ranges, source=str(source), diffusion_source=description,
                diffusion_train=frames.to(device),
                evaluation_scale=train.var(dim=0, unbiased=False).mean().sqrt().clamp_min(1e-8).to(device))
    return data
