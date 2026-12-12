"""Single-frame generation, reconstruction and routing on multivariate observations."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=145, facecolor='white')
    plt.close(fig)


def plot_samples(folder, truth, samples, frames, axes):
    # 使用训练段拟合的同一组 PCA 轴，生成样本之间没有时间顺序。
    fig, panels = plt.subplots(1, 2, figsize=(8, 3.6), sharex=True, sharey=True,
                               layout='constrained')
    for panel, values, title, color in zip(panels, (truth, samples), ('Held-out', 'Generated'),
                                           ('#17669a', '#bd4d23')):
        panel.scatter(*(values @ axes).T, s=10, alpha=.65, linewidths=0, color=color)
        panel.set(title=title, xlabel='PC 1')
        panel.grid(alpha=.18)
    panels[0].set_ylabel('PC 2')
    _save(fig, folder / 'sample.png')

    # 动画只跟踪一个样本的扩散去噪过程，横轴是观测通道。
    fig, ax = plt.subplots(figsize=(7, 3.4), layout='constrained')
    channels = np.arange(1, frames.shape[1] + 1)
    line, = ax.plot(channels, frames[0], color='#17669a', lw=1)
    limit = max(1e-6, 1.05 * np.abs(frames).max())
    ax.set(xlabel='Channel', ylabel='Standardized value', ylim=(-limit, limit))
    ax.locator_params(axis='x', integer=True)
    ax.grid(alpha=.18)

    def update(index):
        line.set_ydata(frames[index])
        ax.set_title(f'Diffusion denoising   ·   Snapshot {index + 1} / {len(frames)}')

    animation = FuncAnimation(fig, update, frames=len(frames))
    animation.save(folder / 'trajectories.gif', writer=PillowWriter(fps=8), dpi=100)
    plt.close(fig)


def plot_reconstruction(folder, truth, recovered):
    # 固定等距通道，便于对比三种模式的逐帧重建。
    channels = np.linspace(0, truth.shape[1] - 1, min(4, truth.shape[1]), dtype=int)
    fig, panels = plt.subplots(len(channels), 1, figsize=(10, 1.65 * len(channels) + .55),
                               sharex=True, squeeze=False, layout='constrained')
    for ax, channel in zip(panels[:, 0], channels):
        ax.plot(truth[:, channel], color='#17669a', lw=1.4, label='Ground truth')
        ax.plot(recovered[:, channel], color='#bd4d23', lw=1, alpha=.85, label='Reconstruction')
        ax.set_ylabel(f'Ch. {channel + 1}')
        ax.margins(x=0)
        ax.grid(alpha=.18)
    panels[0, 0].legend(loc='lower center', bbox_to_anchor=(.5, 1), frameon=False, ncol=2)
    panels[-1, 0].set_xlabel('Test sample index')
    fig.supylabel('Standardized value', fontsize=10)
    _save(fig, folder / 'reconstruction.png')


def plot_trajectory(folder, truth, recovered, axes, times, system):
    """同一段真实时间的观测与逐帧重建，沿用训练集的 PCA 轴。"""
    if len(times) != len(truth) or truth.shape != recovered.shape:
        raise ValueError('Expected aligned test frames, reconstructions and timestamps.')
    # 取第一段连续 48 小时，包含起止帧。缺测前后不连线。
    rate = 6 if system == 'weather' else 1
    size = 48 * rate + 1
    bounds = np.r_[0, np.flatnonzero(np.diff(times) != 1) + 1, len(times)]
    starts = bounds[:-1][np.diff(bounds) >= size]
    if not len(starts):
        raise ValueError('No continuous 48-hour test interval.')
    window = slice(starts[0], starts[0] + size)
    hours = (times[window] - times[starts[0]]) / rate
    real, recon = truth[window] @ axes, recovered[window] @ axes

    fig, panels = plt.subplots(2, 2, figsize=(10, 6), height_ratios=[2.6, 1],
                               layout='constrained')
    panels[0, 1].sharex(panels[0, 0])
    panels[0, 1].sharey(panels[0, 0])
    for ax, points, title in zip(panels[0], (real, recon), ('Observed', 'Reconstructed')):
        ax.plot(*points.T, color='#354457', lw=.9, alpha=.46)
        dots = ax.scatter(*points.T, c=hours, cmap='viridis', s=13, linewidths=0, zorder=3)
        ax.scatter(*points[[0, -1]].T, c=[0, 48], cmap='viridis', s=55,
                   edgecolors='black', linewidths=.9, zorder=4)
        ax.set(title=title, xlabel='PC 1', ylabel='PC 2')
        ax.grid(alpha=.18)
    fig.colorbar(dots, ax=panels[0].tolist(), ticks=np.arange(0, 49, 12), label='Elapsed hours')

    # 在投影轨迹交叠的位置，可按相同时间点对照两个分量。
    for i, ax in enumerate(panels[1]):
        ax.plot(hours, real[:, i], color='#17669a', lw=1.5, label='Observed')
        ax.plot(hours, recon[:, i], color='#bd4d23', lw=1.1, ls='--', label='Reconstructed')
        ax.set(xlabel='Elapsed hours', xticks=np.arange(0, 49, 6), ylabel=f'PC {i + 1}')
        ax.margins(x=0)
        ax.grid(alpha=.18)
    panels[1, 0].legend(loc='lower left', bbox_to_anchor=(0, 1), ncol=2, frameon=False)
    fig.suptitle(f'{system.capitalize()}   ·   {size} frames at {60 // rate} min intervals')
    _save(fig, folder / 'trajectory_pca.png')


def plot_gates(folder, projected, weights):
    count = weights.shape[1]
    cols = min(12, int(np.ceil(np.sqrt(count))))
    rows = (count + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(min(18, 3 * cols) + .65, min(21, 2.5 * rows) + .4),
                             sharex=True, sharey=True, squeeze=False, layout='constrained')
    for index, ax in enumerate(axes.flat):
        if index >= count:
            ax.set_visible(False)
            continue
        # 高权重点后绘制，避免被相邻的低权重点挡住。
        order = np.argsort(weights[:, index])
        image = ax.scatter(*projected[order].T, c=weights[order, index], cmap='viridis',
                           vmin=0, vmax=1, s=5 if count <= 24 else 2, linewidths=0)
        ax.set_title(f'Expert {index + 1}', fontsize=9)
        ax.tick_params(labelsize=7)
    fig.colorbar(image, ax=list(axes.flat)[:count], label='Gate weight', shrink=.85, aspect=32)
    fig.supxlabel('PC 1', fontsize=10)
    fig.supylabel('PC 2', fontsize=10)
    _save(fig, folder / 'gate_weights_by_expert.png')

    fig, ax = plt.subplots(figsize=(10, min(8, 2.5 + .08 * count)), layout='constrained')
    image = ax.imshow(weights.T, cmap='viridis', vmin=0, vmax=1, aspect='auto',
                      interpolation='nearest',
                      extent=(-.5, len(weights) - .5, count + .5, .5))
    ax.set(xlabel='Test sample index', ylabel='Expert')
    ax.set_yticks(np.arange(1, count + 1, max(1, int(np.ceil(count / 16)))))
    fig.colorbar(image, ax=ax, label='Gate weight', pad=.02)
    _save(fig, folder / 'gate_weights_over_time.png')
