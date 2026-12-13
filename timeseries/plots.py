"""单帧与延迟窗口的生成、重建和路由可视化。"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=145, facecolor='white')
    plt.close(fig)


def plot_samples(folder, truth, samples, frames, ds):
    # 投影已使用同一组训练集均值与 PCA 轴。生成点没有时间顺序。
    fig, panels = plt.subplots(1, 2, figsize=(8, 3.6), sharex=True, sharey=True,
                               layout='constrained')
    for ax, points, title, color in zip(panels, (truth, samples), ('Held-out', 'Generated'),
                                         ('#17669a', '#bd4d23')):
        ax.scatter(*points.T, s=12, alpha=.7, linewidths=0, color=color)
        ax.set(title=title, xlabel='PC 1')
        ax.grid(alpha=.18)
    panels[0].set_ylabel('PC 2')
    _save(fig, folder / 'sample.png')

    # 动画跟踪一个样本的去噪过程。单帧横轴为变量，窗口横轴为滞后步。
    fig, ax = plt.subplots(figsize=(7, 3.5), layout='constrained')
    if ds.M == 1:
        series = frames[:, :, None]
        ax.set_xlabel('Variable index')
    else:
        series = frames.reshape(len(frames), ds.M, ds.C)
        ax.set_xlabel('Lag index (0 = current)')
    lines = ax.plot(np.arange(series.shape[1]), series[0], lw=1.25)
    limit = max(1e-6, 1.05 * np.abs(series).max())
    ax.set(ylabel='Standardized value', ylim=(-limit, limit))
    ax.grid(alpha=.18)
    if len(lines) > 1:
        ax.legend(lines, [f'V{i+1}' for i in range(len(lines))], loc='upper left',
                  bbox_to_anchor=(1, 1), fontsize=8, frameon=False)

    def update(index):
        for line, values in zip(lines, series[index].T):
            line.set_ydata(values)
        ax.set_title(f'Diffusion denoising    {index+1} / {len(series)}')

    animation = FuncAnimation(fig, update, frames=len(series))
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


def plot_trace(folder, real, decoded, name):
    """原始轨迹和重建轨迹逐点对应，按相同的连续时间步着色。"""
    n = min(len(real), 288)
    fig, panels = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(9, 4), layout='constrained')
    for ax, points, title in zip(panels, (real, decoded), ('Observed', 'Reconstructed')):
        ax.plot(*points[:n].T, color='#43576a', alpha=.45, lw=.7)
        dots = ax.scatter(*points[:n].T, c=np.arange(n), s=12, cmap='viridis', linewidths=0)
        ax.set(title=title, xlabel='PC 1')
        ax.grid(alpha=.18)
    panels[0].set_ylabel('PC 2')
    fig.colorbar(dots, ax=panels.tolist(), label='Elapsed samples')
    fig.suptitle(name)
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
