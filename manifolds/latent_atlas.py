"""Compare observed geometry, phase1 PCA, and the chosen expert's native code."""

import math
from pathlib import Path
import tempfile

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
import torch

from .plots import display_coordinates


PALETTE = LinearSegmentedColormap.from_list(
    'arclength', ['#cf3845', '#ca8617', '#439453', '#1a9d9c',
                  '#3564c5', '#8652b1', '#c3368a', '#cf3845'])


def _point_styles(system, low, parameters):
    if system in ('circle', 'trefoil', 'spiral'):
        if system == 'spiral':
            radius = np.linalg.norm(low, axis=1)
            return np.arange(len(low)), PALETTE(.8 * radius / radius.max()), False
        if system == 'trefoil':
            angle = parameters[0][:len(low)]
        else:
            angle = np.arctan2(low[:, 1], low[:, 0]) % (2 * np.pi)
        order = np.argsort(angle)
        curve = low[order]
        steps = np.linalg.norm(curve - np.roll(curve, -1, axis=0), axis=1)
        arclength = np.r_[0., np.cumsum(steps[:-1], dtype=np.float64)] / steps.sum(dtype=np.float64)
        return order, PALETTE(arclength), True
    if system == 'klein' and low.shape[-1] == 4:
        # Include the hidden fourth coordinate so overlapping display branches differ in color.
        u = np.arctan2(low[:, 1], low[:, 0]) % (2 * np.pi)
        cos_v = np.clip(3 * np.hypot(low[:, 0], low[:, 1]) - 2, -1, 1)
        z, w = np.clip(3 * low[:, 2:4], -1, 1).T
        invariant = .75 * cos_v + .125 * z + .125 * w
        rgb = .50 + .40 * np.column_stack([np.cos(u), np.sin(u), invariant])
    else:
        # Continuous RGB coordinates on the original observed surface.
        xyz = (low - low.min(axis=0)) / np.maximum(np.ptp(low, axis=0), 1e-6)
        rgb = .12 + .76 * xyz
    return np.arange(len(low)), rgb, False


def _pca(features, dimension):
    centered = features.astype(np.float64) - features.mean(axis=0, dtype=np.float64)
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    component = axes[:dimension].copy()
    component *= np.sign(component[np.arange(dimension), np.abs(component).argmax(axis=1)])[:, None]
    return centered @ component.T


def _render_panel(fig, column, points, colors, closed):
    position = [(column + .02) / 3, .035, .956 / 3, .93]
    ndim = points.shape[1]
    ax = fig.add_axes(position, projection='3d' if ndim == 3 else None)
    ax.set_axis_off()
    ranges = np.maximum(np.ptp(points, axis=0), max(np.ptp(points) * .04, 1e-6))
    center = (points.min(axis=0) + points.max(axis=0)) * .5
    limits = list(zip(center - .56 * ranges, center + .56 * ranges))
    ax.set(xlim=limits[0], ylim=limits[1])
    if ndim == 3:
        ax.set(zlim=limits[2])
        ax.set_box_aspect(ranges, zoom=1.14)
        ax.set_proj_type('ortho')
        ax.view_init(elev=24, azim=-57)
    else:
        ax.set_aspect('equal', adjustable='box')
    if closed:
        segments = np.stack([points, np.roll(points, -1, axis=0)], axis=1)
        collection = Line3DCollection if ndim == 3 else LineCollection
        ax.add_collection(collection(segments, colors=colors, linewidths=2.7, clip_on=False))
    else:
        options = {'depthshade': False} if ndim == 3 else {}
        ax.scatter(*points.T, c=colors, s=7.7, linewidths=0, clip_on=False, **options)


def _render_charts(fig, coords, colors, dimension):
    count = len(coords)
    if dimension == 1:
        ax = fig.add_axes([(2 + .075)/3, .09, .85/3, .82])
        ax.set_axis_off()
        nonempty = [z[:, 0] for z in coords if len(z)]
        left = min(float(z.min()) for z in nonempty)
        right = max(float(z.max()) for z in nonempty)
        padding = max(.05 * (right - left), 1e-6)
        ax.set(xlim=(left-padding, right+padding), ylim=(-.5, count-.5))
        rng = np.random.default_rng(20261206)
        for k, (z, color) in enumerate(zip(coords, colors)):
            # Vertical jitter separates colors on the strip; only x is a feature.
            vertical = count - 1 - k + rng.uniform(-.037, .037, size=len(z))
            ax.scatter(z[:, 0], vertical, c=color, s=4, linewidths=0)
    else:
        assert dimension == 2
        cols = math.ceil(math.sqrt(count))
        rows = math.ceil(count / cols)
        span = max(float(np.ptp(z, axis=0).max()) for z in coords if len(z))
        half = max(.56 * span, 1e-6)
        for k, (z, color) in enumerate(zip(coords, colors)):
            row, col = divmod(k, cols)
            ax = fig.add_axes([(2 + .055 + col*.89/cols)/3, .055 + (rows-1-row)*.89/rows,
                               .84/(3*cols), .84/rows])
            ax.set_axis_off()
            if len(z):
                midpoint = (z.max(axis=0) + z.min(axis=0)) / 2
                ax.set(xlim=(midpoint[0]-half, midpoint[0]+half),
                       ylim=(midpoint[1]-half, midpoint[1]+half))
                ax.set_aspect('equal', adjustable='box')
                ax.scatter(z[:, 0], z[:, 1], c=color, s=4.3, linewidths=0)


@torch.no_grad()
def save_latent_atlas(path, model, dataset, system, low_data, parameters=()):
    """Plot the same clean points at t=.99 with one shared per-point color map."""
    path = Path(path)
    low = low_data.detach().cpu().numpy()
    order, colors, closed = _point_styles(system, low, parameters)
    low = low[order]
    param = next(model.parameters())
    high = torch.as_tensor(dataset.project_up(low), device=param.device, dtype=param.dtype)
    h = model.autoencoder.encode(high, high.new_full((len(high), 1), .99))
    codes = torch.stack([expert.encoder(h) for expert in model.moe.experts], dim=1)
    labels = model.moe.gate(h).softmax(dim=-1).argmax(dim=-1)
    selected = codes[torch.arange(len(h), device=h.device), labels].cpu().numpy()
    labels = labels.cpu().numpy()
    masks = [labels == k for k in range(codes.shape[1])]

    plot_height, heading_height = 4.8, .5
    fig = plt.figure(figsize=(14.4, plot_height + heading_height), dpi=180, facecolor='white')
    temporary = None
    try:
        view = display_coordinates(low)
        _render_panel(fig, 0, view, colors, closed)
        _render_panel(fig, 1, _pca(h.cpu().numpy(), view.shape[1]), colors, closed)
        _render_charts(fig, [selected[mask] for mask in masks],
                      [colors[mask] for mask in masks], selected.shape[1])
        plot_fraction = plot_height / fig.get_figheight()
        for ax in fig.axes:
            x, y, width, height = ax.get_position(original=True).bounds
            ax.set_position([x, y * plot_fraction, width, height * plot_fraction])
        original_title = 'Original manifold (3D view)' if low.shape[-1] > 3 else 'Original manifold'
        titles = (original_title, 'Phase 1 encoding (PCA)', 'Top-1 expert codes')
        for column, title in enumerate(titles):
            fig.text((column + .5) / 3, (1 + plot_fraction) / 2, title,
                     ha='center', va='center', fontsize=16, color='#262626')
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.png', delete=False) as handle:
            temporary = Path(handle.name)
            fig.savefig(handle, format='png', facecolor='white')
        temporary.replace(path)
    finally:
        plt.close(fig)
        if temporary is not None:
            temporary.unlink(missing_ok=True)
