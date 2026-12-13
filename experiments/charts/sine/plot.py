"""Show the selected coordinate and all-window residual as phase varies on the sine delay curve."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

root = Path(__file__).resolve().parent / 'out'
plt.rcParams.update(
    {
        'font.family': 'Noto Sans CJK JP',
        'axes.unicode_minus': False,
        'font.size': 11,
        'text.color': '#1b2f40',
        'axes.labelcolor': '#42556c',
        'axes.edgecolor': '#c2cdd4',
        'xtick.color': '#42556c',
        'ytick.color': '#42556c',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.titlepad': 14,
    }
)
colors = ['#1266a0', '#008970']
fig, panels = plt.subplots(2, 3, figsize=(13.2, 6), width_ratios=[0.68, 1.15, 1.28])
for (left, mid, right), name, arc, title in zip(
    panels, ['closed', 'open'], [360, 270], ['完整周期', '保留四分之三周期']
):
    closed = name == 'closed'
    data = np.load(root / name / 'score_k2_s1.npz')
    ref = np.load(root / name / 'score_k1_s1.npz')
    size = len(data['err'])
    x = np.linspace(0, arc, size, endpoint=not closed)
    theta = np.deg2rad(x)
    left.plot(np.cos(theta), np.sin(theta), lw=7, color='#ccd2de', solid_capstyle='round')
    right.semilogy(x, ref['err'], color='#bc4b2d', lw=1.3, label='K1', zorder=2)
    right.semilogy(x, data['err'], color='#1266a0', lw=1.6, label='K2 Top1', zorder=3)
    for e, c in enumerate(colors):
        sel = data['top'] == e
        if not sel.any():
            continue
        left.plot(np.where(sel, np.cos(theta), np.nan), np.sin(theta), lw=6, color=c, solid_capstyle='butt')
        z = data['z'][sel]
        trace = np.full(size, np.nan)
        trace[sel] = (z - z.min()) / np.ptp(z)
        mid.plot(x, trace, color=c, lw=2, label=f'专家 {e}    {sel.mean():.1%}')
    left.axis('off')
    left.set(aspect='equal', xlim=(-1.14, 1.14), ylim=(-1.14, 1.14))
    left.set_title(title, pad=4)
    mid.legend(loc='lower center', bbox_to_anchor=(0.5, 1), frameon=False, ncol=2, fontsize=9)
    mid.set_ylabel('专家坐标（各自缩放至 0–1）')
    right.set_ylabel('24 步窗口的重建 RMSE')
    right.set_ylim(0.0005, 3.2)
    right.legend(loc='lower center', bbox_to_anchor=(0.5, 1), frameon=False, ncol=2, fontsize=9)
    right.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    for ax in (mid, right):
        ax.set_xlim(0, 360)
        ax.set_xticks(range(0, 361, 90), [f'{v}°' for v in range(0, 361, 90)])
        if not closed:
            ax.axvspan(270, 360, color='#ebeff2')
        ax.grid(color='#e5e9ef', lw=0.75)
        ax.set_axisbelow(True)
        if not closed:
            ax.set_xlabel('窗口末端的相位')
fig.subplots_adjust(top=0.92, bottom=0.1, hspace=0.46, wspace=0.31, left=0.03, right=0.966)
fig.savefig(root / 'sine_windows.png', dpi=170, facecolor='white')
