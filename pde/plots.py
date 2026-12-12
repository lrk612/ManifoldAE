"""Display native physical fields and chart routing for the PDE systems."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Circle
import numpy as np


SYSTEM_NAMES = {'lo': 'Lambda–omega', 'ks': 'KS bursting', 'fhn': 'FitzHugh–Nagumo',
                'fhn_stable': 'FitzHugh–Nagumo (periodic)', 'cylinder': 'Cylinder wake'}
FIELD_CMAP = plt.get_cmap('RdBu_r').copy()
FIELD_CMAP.set_bad('#f4f4f4')


def _array(values):
    if hasattr(values, 'detach'):
        values = values.detach().cpu().numpy()
    return np.asarray(values)


def _save(figure, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=145, facecolor='white')
    plt.close(figure)


def _field_stack(values, field_shape):
    return _array(values).reshape(-1, *field_shape)


def _is_difference(label):
    name = label.lower()
    return any(tag in name for tag in ('error', 'difference', 'delta', 'jump', 'residual', 'δ'))


def _limits(fields, labels):
    # Scale reference and generated fields together, with separate limits for errors.
    references = [field for field, label in zip(fields, labels)
                  if label.lower() in ('truth', 'ground truth', 'reference', 'original', 'data')]
    regular = [field for field, label in zip(fields, labels) if not _is_difference(label)]
    errors = [field for field, label in zip(fields, labels) if _is_difference(label)]

    def scale(group):
        finite = np.concatenate([np.abs(field[np.isfinite(field)]) for field in group])
        return max(1e-8, float(np.quantile(finite, .995))) if finite.size else 1.0

    base = scale(references or regular or errors)
    difference = scale(errors) if errors else base
    return Normalize(-base, base), Normalize(-difference, difference)


def vorticity(velocity):
    # The saved array axes are channel, streamwise, cross-stream.
    nx, ny = velocity.shape[-2:]
    dx, dy = 380 / nx, 180 / ny
    x = dx * (np.arange(nx) + .5)
    y = dy * (np.arange(ny) + .5)
    solid = (x[:, None] - 65)**2 + (y[None, :] - 90)**2 <= 20**2
    omega = (np.gradient(velocity[:, 1], dx, axis=-2)
             - np.gradient(velocity[:, 0], dy, axis=-1))
    return np.where(solid, np.nan, omega).transpose(0, 2, 1)[:, None]


def _profiles(path, labels, stacks, title):
    # Unconditional samples are independent snapshots, not a time sequence.
    count = len(stacks[0])
    figure, axes = plt.subplots(count, len(labels), figsize=(3.3 * len(labels), 1.5 * count),
                                sharex=True, squeeze=False, layout='constrained')
    limit = 1.05 * max(np.abs(stack).max() for label, stack in zip(labels, stacks)
                       if not _is_difference(label))
    for column, (label, stack) in enumerate(zip(labels, stacks)):
        error = _is_difference(label)
        bound = max(1e-8, 1.05 * np.abs(stack).max() if error else limit)
        for row, profile in enumerate(stack[:, 0]):
            ax = axes[row, column]
            ax.plot(profile, linewidth=1.3, color='#bd4d23' if error else '#17669a')
            ax.set(xlim=(0, len(profile) - 1), ylim=(-bound, bound))
            ax.grid(alpha=.2)
            if row == 0:
                ax.set_title(label, fontsize=10)
            if column == 0:
                ax.set_ylabel('u')
    figure.supxlabel('Spatial index', fontsize=10)
    figure.suptitle(title or SYSTEM_NAMES['ks'], fontsize=13)
    _save(figure, path)


def plot_field(path, system, field_shape, channels, panels, *, frames=None, title=None):
    """Compare fields with fixed reference color limits and a separate error scale."""
    labels = list(panels)
    stacks = [_field_stack(value, field_shape) for value in panels.values()]
    if not stacks or len({len(stack) for stack in stacks}) != 1:
        raise ValueError('Field panels need the same nonzero number of frames')
    length = len(stacks[0])
    if not length:
        raise ValueError('Field panels need the same nonzero number of frames')
    indexes = (np.linspace(0, length - 1, min(4, length), dtype=int) if frames is None
               else np.asarray(frames, dtype=int))
    stacks = [stack[indexes] for stack in stacks]
    if system == 'ks':
        _profiles(path, labels, stacks, title)
        return
    if system == 'cylinder':
        stacks = [vorticity(stack) for stack in stacks]
        channels = ('Vorticity',)
    rows = len(indexes) * len(channels)
    height = 1.35 if system == 'cylinder' else 1.7
    figure, axes = plt.subplots(rows, len(labels), figsize=(3.25 * len(labels), height * rows + .6),
                                squeeze=False, layout='constrained')
    for channel, name in enumerate(channels):
        main, diff = _limits([stack[:, channel] for stack in stacks], labels)
        groups = {False: [], True: []}
        for frame, index in enumerate(indexes):
            row = channel * len(indexes) + frame
            for column, (label, stack) in enumerate(zip(labels, stacks)):
                ax = axes[row, column]
                error = _is_difference(label)
                options = {'extent': (0, 380, 0, 180)} if system == 'cylinder' else {}
                image = ax.imshow(stack[frame, channel], origin='lower', interpolation='nearest',
                                  cmap=FIELD_CMAP, norm=diff if error else main, **options)
                groups[error].append((ax, image))
                if system == 'cylinder':
                    ax.add_patch(Circle((65, 90), 20, color='#343a44', linewidth=0))
                if row == 0:
                    ax.set_title(label, fontsize=10)
                if column == 0:
                    ax.set_ylabel(f'{name}\nFrame {index}', fontsize=8)
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
        for group in groups.values():
            if group:
                bar = figure.colorbar(group[0][1], ax=[ax for ax, _ in group], shrink=.85,
                                      pad=.02, extend='both')
                bar.ax.tick_params(labelsize=8)
    figure.suptitle(title or SYSTEM_NAMES.get(system, system), fontsize=13)
    _save(figure, path)


def plot_gate(path, system, weights, dt):
    weights = _array(weights)
    times = dt * np.arange(len(weights))
    top = weights.argmax(axis=1)
    switches = np.flatnonzero(top[1:] != top[:-1]) + 1
    figure, ax = plt.subplots(figsize=(7.4, 2.75), layout='constrained')
    for expert, values in enumerate(weights.T):
        ax.plot(times, values, label=f'Expert {expert + 1}', linewidth=1.1)
    if switches.size:
        ax.vlines(times[switches], 0, 1, color='0.55', alpha=.18, linewidth=.7)
    ax.set(title=SYSTEM_NAMES.get(system, system), xlabel='Time', ylabel='Gate weight', ylim=(-.02, 1.02))
    ax.legend(frameon=False, ncol=min(4, weights.shape[1]), fontsize=8)
    _save(figure, path)


def plot_gate_atlas(path, system, projected, weights):
    """Display each held-out gate on the same train-fitted PCA coordinates."""
    projected, weights = _array(projected), _array(weights)
    count = weights.shape[1]
    cols = 2 if count == 4 else min(3, count)
    rows = (count + cols - 1) // cols
    figure, axes = plt.subplots(rows, cols, figsize=(3.25 * cols, 2.7 * rows),
                                sharex=True, sharey=True, squeeze=False, layout='constrained')
    for index, ax in enumerate(axes.flat):
        if index >= count:
            ax.set_visible(False)
            continue
        image = ax.scatter(projected[:, 0], projected[:, 1], c=weights[:, index],
                           vmin=0, vmax=1, cmap='viridis', s=7, linewidths=0)
        ax.set_title(f'Expert {index + 1}', fontsize=10)
    figure.colorbar(image, ax=list(axes.flat)[:count], label='Gate weight', shrink=.84)
    figure.supxlabel('PC 1', fontsize=10)
    figure.supylabel('PC 2', fontsize=10)
    figure.suptitle(SYSTEM_NAMES.get(system, system), fontsize=13)
    _save(figure, path)
