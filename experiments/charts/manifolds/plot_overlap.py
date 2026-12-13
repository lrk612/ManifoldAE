"""Use the original decoder and both experts at the same point. Unit circle, seed 1."""

import numpy as np
import torch
from measure import OUT, read, load, outputs
from manifolds.run import prepare
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import Patch

plt.rcParams.update(
    {
        'font.family': 'Noto Sans CJK JP',
        'axes.unicode_minus': False,
        'font.size': 11,
        'text.color': '#192535',
        'axes.labelcolor': '#42505c',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.edgecolor': '#a4aeb5',
        'xtick.color': '#536170',
        'ytick.color': '#536170',
        'axes.titlepad': 12,
    }
)
pr = prepare('circle', 1)[0].projection_matrix.astype('d')
model = load('circle')
arcs = sorted([row for row in read('arcs.csv') if int(row['seed']) == 1], key=lambda row: int(row['expert']))
choices = [row for row in read('overlap.csv') if int(row['seed']) == 1]
seams = [min(choices, key=lambda r: abs(float(r['boundary_deg']) - float(arc['entry_deg']))) for arc in arcs]
c = ['#096eaa', '#00886f', '#bd4722']
ink = '#273745'
bg = '#e4f4ef'
fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0), sharey=True)
fig.subplots_adjust(left=0.09, right=0.98, top=0.75, bottom=0.19, wspace=0.1)
d = np.linspace(-12.0, 12.0, 2401)
for ax, title, row in zip(axes, ['A', 'B'], seams):
    t = np.deg2rad(d + float(row['boundary_deg']))
    q = np.c_[np.cos(t), np.sin(t)]
    x = torch.from_numpy(q @ pr.T)
    gate, _, _, _, soft, ys, _ = outputs(model, x)
    # At the exact switch both experts have weight 1/2.
    torch.testing.assert_close(soft, torch.einsum('bk,bkd->bd', gate, ys))
    mid = len(d) // 2
    np.testing.assert_allclose(
        torch.linalg.vector_norm(soft[mid] - x[mid]).item(), float(row['output_avg_err']), atol=1e-9
    )
    lengths = [float(row[key + '_deg_05']) for key in ['left', 'right', 'total']]
    ax.set_title(f"切换点 {title}    两位专家同时达标的弧宽 {lengths[-1]:.2f}°", fontsize=13, color=ink)
    ax.axvspan(-lengths[0], lengths[1], color=bg)
    ax.axhline(0.05, color='#a6b0b8', lw=1, ls='--')
    ax.axvline(0, color='#6c7b8c', ls=':', lw=1.35)
    for y, color, label in zip(
        [ys[:, 0], ys[:, 1], soft], c, ['只用专家 0', '只用专家 1', 'Soft 逐专家解码后加权']
    ):
        ax.plot(d, torch.linalg.vector_norm(y - x, dim=-1).numpy(), color=color, label=label, lw=1.9)
    ax.set_xlim(-12, 12)
    ax.set_xticks([-12, -8, -4, 0, 4, 8, 12])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, pos: f'{int(value)}°'))
    ax.set_xlabel('相对切换点的角度', labelpad=6)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 0.22)
    ax.set_yticks([0, 0.05, 0.10, 0.15, 0.20])
    ax.grid(axis='y', color='#e5eaee', lw=0.8)
axes[0].set_ylabel('64 维观测重建误差（单位圆半径为 1）')
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles + [Patch(color=bg)],
    labels + ['两位专家单独解码误差均 ≤ 0.05'],
    loc='upper center',
    ncol=4,
    fontsize=10.5,
    frameon=False,
    bbox_to_anchor=(0.5, 1.02),
    columnspacing=1.8,
)
fig.savefig(OUT / 'circle_overlap.png', dpi=175, bbox_inches='tight', pad_inches=0.15)
