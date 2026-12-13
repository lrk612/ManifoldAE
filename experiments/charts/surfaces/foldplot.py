"""Plot short paths with distinct endpoints that share a code inside one expert."""
import csv
import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.ticker import MaxNLocator
from verify import margin_bound
import folds as f
import numpy as np


def path(name):
    f.load(name)
    with (f.OUT / f'{name}_256_folds.csv').open() as stream:
        row = max(csv.DictReader(stream), key=lambda r: float(r['dx']), default=None)
    if row is None:
        return None
    k = int(row['expert'])
    a, b = np.array([[float(row[u]), float(row[v])] for u, v in [('u1', 'v1'), ('u2', 'v2')]])
    # Join the endpoints by a straight line in the local parameters.
    # Certify the same Top1 decision all the way, separately from the grid paths.
    t = np.linspace(0, 1, 2001)
    try:
        _, m, lb = margin_bound(np.r_[a, b][None], k)
        p = a + (b - a) * t[:, None]
    except ValueError:
        # A region can be non-convex. Follow its verified grid path in that case.
        segments = np.loadtxt(
            f.OUT / f"{name}_256_component{row['component']}_path.csv",
            delimiter=',', skiprows=1, ndmin=2,
        )
        _, m, lb = margin_bound(segments, k)
        pos = t * len(segments)
        idx = np.minimum(pos.astype(int), len(segments) - 1)
        starts, ends = segments[idx, :2], segments[idx, 2:]
        p = starts + (ends - starts) * (pos - idx)[:, None]
    x = f.native(p) @ f.pr.T
    h = f.latent(p)
    g = f.model.moe.gate(h).softmax(1)[:, k].numpy()
    z = f.encode(p, k)
    y = f.decoded(h, k)
    norm = lambda q: np.linalg.norm(q - q[0], axis=1)
    print(
        name,
        k,
        'min gate',
        g.min(),
        'margin bound',
        lb,
        'subdivisions',
        m,
        'delta x,z,y',
        norm(x)[-1],
        norm(z)[-1],
        norm(y)[-1],
    )
    return k, t, norm(x), norm(y), z - z[0]


def plot():
    fig, axs = plt.subplots(2, 2, figsize=(9.8, 5.45))
    fig.subplots_adjust(left=0.195, right=0.944, bottom=0.158, top=0.855, wspace=0.34, hspace=0.39)
    ink = '#192f46'
    mpl.rcParams.update(
        {
            'text.color': ink,
            'axes.edgecolor': '#c3cdd8',
            'xtick.color': ink,
            'ytick.color': ink,
            'axes.labelcolor': ink,
        }
    )
    for i, (label, name) in enumerate([('Torus', 'torus'), ('Möbius', 'mobius')]):
        a, b = axs[i]
        result = path(name)
        if result is None:
            for ax in (a, b):
                ax.axis('off')
            a.text(0, 0.5, label + ' · No collision detected')
            continue
        k, t, dx, dy, z = result
        a.plot(t, dx, lw=2.3, c='#405dbe', label='Input')
        a.plot(t, dy, lw=2.3, c='#d65b30', label='Top-1 reconstruction')
        a.scatter([1, 1], [dx[-1], dy[-1]], s=22, c=['#405dbe', '#d65b30'], zorder=4)
        a.set_xticks([0, 0.5, 1], ['A', 'midpoint', 'B'])
        a.yaxis.set_major_locator(MaxNLocator(4))
        a.set_ylim(-dx[-1] * 0.06, dx[-1] * 1.12)
        b.add_collection(
            LineCollection(
                np.stack([z[:-1], z[1:]], axis=1),
                array=t[:-1],
                cmap='viridis',
                linewidths=2.8,
                capstyle='round',
            )
        )
        b.autoscale()
        b.margins(0.19)
        b.xaxis.set_major_locator(MaxNLocator(4))
        b.yaxis.set_major_locator(MaxNLocator(4))
        b.scatter([0], [0], s=36, color=ink, zorder=6)
        b.annotate(
            'z(A) = z(B)',
            (0, 0),
            xytext=(6, 7) if i == 0 else (0, -18),
            ha='left' if i == 0 else 'center',
            textcoords='offset points',
            fontsize=9,
            weight='bold',
        )
        fig.text(
            0.028,
            0.687 - i * 0.408,
            label + '\nExpert ' + str(k),
            ha='left',
            va='center',
            fontsize=12,
            color=ink,
            weight='bold',
            linespacing=1.35,
        )
        for ax in (a, b):
            ax.grid(color='#e6ebf1')
            ax.set_axisbelow(True)
            for side in ['top', 'right']:
                ax.spines[side].set_visible(False)
            ax.tick_params(labelsize=9, length=0)
        if not i:
            a.set_title('Distance from each starting point', pad=14, color=ink, fontsize=12)
            b.set_title('2D code relative to z(A)', pad=14, color=ink, fontsize=12)
    axs[1, 0].legend(
        loc='upper center',
        bbox_to_anchor=(0.5, -0.177),
        ncol=2,
        frameon=False,
        fontsize=9,
        columnspacing=1.0,
    )
    cb = fig.colorbar(
        mpl.cm.ScalarMappable(cmap='viridis'),
        cax=fig.add_axes([0.65, 0.056, 0.248, 0.019]),
        orientation='horizontal',
        ticks=[0, 0.5, 1],
    )
    cb.ax.set_xticklabels(['A', 'midpoint', 'B'])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=9, length=0)
    fig.savefig(f.OUT / 'fold_paths.png', dpi=165)


if __name__ == '__main__':
    plot()
