"""圆上双专家的分区和逐点重建。坐标可视化只做正向线性缩放。"""

import numpy as np
from measure import OUT, N, read, native, load, scan
from manifolds.run import prepare
import matplotlib.pyplot as plt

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
        'axes.titlepad': 15,
    }
)
n = N
pr = prepare('circle', 1)[0].projection_matrix.astype('d')
q = native('circle', n)
one = scan(load('circle', k=1), pr, q)
two = scan(load('circle'), pr, q)
wide_result = scan(load('circle', k=1, width=192), pr, q)
theta = 360 * (np.arange(n) + 0.5) / n
seams = sorted([row for row in read('arcs.csv') if int(row['seed']) == 1], key=lambda row: int(row['expert']))
t0, t1 = [float(row['entry_deg']) for row in seams]
cut = (t1 - t0) % 360
phi = (theta - t0) % 360
order = phi.argsort()
c = ['#096eaa', '#00886f']
red = '#bd4722'
gray = '#655a83'
ink = '#273745'
fig = plt.figure(figsize=(14.0, 4.6), facecolor='white')
ax, az, ae = fig.subplots(1, 3, gridspec_kw={'width_ratios': [0.91, 1.13, 1.21]})
fig.subplots_adjust(left=0.01, right=0.985, top=0.81, bottom=0.22, wspace=0.28)
ax.axis('off')
ax.set(aspect='equal', xlim=(-1.34, 1.34), ylim=(-1.34, 1.34))
ax.set_title('Top1 选出的两个连续弧段', fontsize=14, color=ink)
for k in [0, 1]:
    a0, a1 = [(t0, t0 + cut), (t0 + cut, t0 + 360)][k]
    t = np.deg2rad(np.linspace(a0, a1, 720))
    ax.plot(np.cos(t), np.sin(t), lw=6, color=c[k], solid_capstyle='round')
    ax.scatter(np.cos(t[0]), np.sin(t[0]), s=56, color='white', edgecolors=ink, linewidths=1.6, zorder=5)
    ax.text(
        1.27 * np.cos(t[0]),
        1.27 * np.sin(t[0]),
        f'{"A" if k==0 else "B"}',
        ha='center',
        va='center',
        color=ink,
        fontsize=13,
    )
    angle = t.mean()
    ax.text(
        0.56 * np.cos(angle),
        0.56 * np.sin(angle),
        f'专家 {k}\n{(a1-a0)/3.6:.1f}%',
        ha='center',
        va='center',
        color=c[k],
        fontsize=11,
    )
ax.text(0, -1.50, '切换处两侧解码距离', ha='center', color=ink, fontsize=11)
ax.text(
    0,
    -1.79,
    f"A   {float(seams[0]['gap']):.4f}      B   {float(seams[1]['gap']):.4f}",
    ha='center',
    color=ink,
    fontsize=11,
)
az.set_title('各弧段内的一维坐标', fontsize=14, color=ink)
ae.set_title('同一角度的重建误差', fontsize=14, color=ink)
for axis in [az, ae]:
    axis.grid(axis='y', color='#e5eaee', lw=0.8)
    axis.set_axisbelow(True)
    axis.axvline(cut, color='#acb5bf', ls='--', lw=1)
    axis.set_xlim(0, 360)
    axis.set_xticks([0, 90, cut, 270, 360], ['A', '90°', 'B', '270°', 'A'])
    axis.set_xlabel('从 A 逆时针绕行的角度', labelpad=7)
for k in [0, 1]:
    keep = order[two['label'][order] == k]
    v = two['z'][keep, k, 0]
    az.plot(phi[keep], (v - v.min()) / np.ptp(v), lw=2.7, color=c[k], label=f'专家 {k}')
az.set_ylim(-0.04, 1.04)
az.set_ylabel('专家坐标（各自缩放至 0 – 1）', labelpad=4)
az.legend(frameon=False, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.10), fontsize=10)
ae.set_yscale('log')
ae.set_ylim(0.001, 3.5)
ae.set_yticks([0.001, 0.01, 0.1, 1], ['0.001', '0.01', '0.1', '1'])
ae.set_ylabel('64 维欧氏距离（单位圆半径为 1）', labelpad=4)
for res, color, name in [(wide_result, gray, '宽 K1'), (one, red, 'K1'), (two, c[0], 'K2 Top1')]:
    ae.plot(
        phi[order],
        res['hard'][order],
        color=color,
        label=name,
        lw=1.25 if res is not two else 1.8,
        alpha=0.94,
    )
ae.legend(
    frameon=False,
    loc='upper center',
    bbox_to_anchor=(0.5, 1.10),
    ncol=3,
    fontsize=10,
    columnspacing=1.2,
    handlelength=1.5,
)
fig.savefig(OUT / 'circle_coordinates.png', dpi=170, bbox_inches='tight', pad_inches=0.15)
