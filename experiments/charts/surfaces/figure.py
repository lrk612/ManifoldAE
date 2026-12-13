"""Show two hemisphere views and the learned coordinate patches. Same colors."""
import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from matplotlib.collections import LineCollection
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from disk import f, sphere_mesh, encode
import numpy as np


def plot():
    f.load('sphere')
    uv, x, tri, area = sphere_mesh(65536)
    k, z = encode(uv)
    experts = np.unique(k)
    cols = 2 + len(experts)
    fig, axs = plt.subplots(1, cols, figsize=(2.8 * cols, 3.7))
    fig.subplots_adjust(left=0.018, right=0.982, bottom=0.202, top=0.873, wspace=0.07)
    col = mpl.colormaps['viridis']
    norm = mpl.colors.Normalize(-1, 1)
    # Longitudes and latitudes trace the same points in all five projections.
    t = np.linspace(0, 1, 800)
    lon = np.stack([np.c_[t * 0 + u, t] for u in np.arange(0, 1, 1 / 12)])
    lat = np.stack([np.c_[t, t * 0 + v] for v in np.arange(1, 6) / 6])
    lines = np.concatenate((lon, lat))
    gx = f.native(lines.reshape(-1, 2))
    gk, gz = encode(lines.reshape(-1, 2))
    idx = np.arange(len(gx)).reshape(-1, len(t))
    pair = np.c_[idx[:, :-1].ravel(), idx[:, 1:].ravel()]
    for j, ax in enumerate(axs):
        if j < 2:
            side = 1 - 2 * j
            p = x[:, [1, 2]] * [side, 1]
            gp = gx[:, [1, 2]] * [side, 1]
            face = tri[(x[:, 0][tri].mean(1) * side >= 0)]
            eligible = gx[:, 0] * side >= 0
            title = '+x view' if j == 0 else '−x view'
        else:
            e = experts[j - 2]
            p = z
            gp = gz
            face = tri[(k[tri] == e).all(1)]
            eligible = gk == e
            title = f'Expert {e}   ·   {100*np.mean(k==e):.1f}%'
        ax.tripcolor(
            Triangulation(*p.T, triangles=face), x[:, 2], shading='gouraud', cmap=col, norm=norm
        )
        seg = pair[eligible[pair].all(1)]
        ax.add_collection(LineCollection(gp[seg], colors='white', linewidths=0.63, alpha=0.75))
        if j < 2:
            # Highlight the learned decision boundaries in both hemisphere views.
            if len(experts) > 1:
                q = np.loadtxt(f.OUT / 'sphere_512_seams.csv', delimiter=',', skiprows=1, ndmin=2)
                pos = f.native(q[:, :2])
                c = pos[pos[:, 0] * side >= 0][:, [1, 2]] * [side, 1]
                ax.scatter(*c.T, color='#172338', s=3, lw=0)
            ax.add_patch(plt.Circle((0, 0), 1, fill=False, color='#283746', lw=0.5))
            ax.set_xlim(-1.06, 1.06)
            ax.set_ylim(-1.06, 1.06)
            # Place expert IDs in visible interiors.
            mesh = np.stack(np.meshgrid(*([np.linspace(-1, 1, 201)] * 2)), -1)
            r2 = np.sum(mesh**2, 2)
            valid = r2 < 1
            xyz = np.c_[side * np.sqrt(1 - r2[valid]), mesh[valid] * [side, 1]]
            ids = np.full(valid.shape, -1)
            ids[valid] = k[cKDTree(x).query(xyz)[1]]
            for e in experts:
                d = distance_transform_edt(ids == e)
                if d.max() < 10:
                    continue
                a, b = mesh.reshape(-1, 2)[d.argmax()]
                ax.text(
                    a,
                    b,
                    str(e),
                    ha='center',
                    va='center',
                    fontsize=11,
                    color='#11233b',
                    bbox=dict(boxstyle='circle,pad=.24', fc='white', ec='none', alpha=0.96),
                )
        else:
            ax.margins(0.05)
        ax.set_aspect('equal')
        ax.set_axis_off()
        fig.text(
            (ax.get_position().x0 + ax.get_position().x1) / 2,
            0.911,
            title,
            ha='center',
            color='#21344a',
            fontsize=12,
        )
    split = 2 / cols - 0.001
    fig.add_artist(mpl.lines.Line2D([split, split], [0.208, 0.94], color='#d2d9e3', linewidth=0.95))
    cb = fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=col),
        cax=fig.add_axes([0.337, 0.099, 0.332, 0.026]),
        orientation='horizontal',
        ticks=[-1, -0.5, 0, 0.5, 1],
    )
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, pad=3, colors='#21344a')
    fig.text(0.327, 0.109, 'Sphere height', va='center', ha='right', fontsize=11, color='#21344a')
    fig.savefig(f.OUT / 'sphere_charts.png', dpi=165)


if __name__ == '__main__':
    plot()
