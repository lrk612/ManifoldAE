"""Draw true XYZ Jacobian arrows in one batched Matplotlib collection."""

import numpy as np
from matplotlib import cm
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection


class _Arrow3DCollection(Line3DCollection):
    def do_3d_projection(self, *args):
        """Project all XYZ vertices together using the native 3D axis camera."""
        if not len(self._segments3d):
            return np.nan
        matrix = self.axes.M
        homogeneous = self._segments3d @ matrix[:, :3].T + matrix[:, 3]
        projected = homogeneous[..., :3] / homogeneous[..., 3:4]
        LineCollection.set_segments(self, projected[..., :2])
        return float(projected[..., 2].min())


def plot_jacobian_arrows_3d(ax, positions, vectors, norms, normalization, alpha):
    """Draw one colored 3D arrow for each finite, nonzero vector.

    ``vectors`` already use data-axis units for the desired display length.
    ``norms`` are original response norms and control color independently.
    """
    positions = np.asarray(positions)
    vectors = np.asarray(vectors)
    norms = np.asarray(norms)
    opacity = np.broadcast_to(np.asarray(alpha), (len(positions),))
    good = (np.isfinite(positions).all(axis=1) & np.isfinite(vectors).all(axis=1)
            & np.any(vectors != 0, axis=1) & np.isfinite(norms)
            & np.isfinite(opacity) & (opacity > 0))
    positions, vectors, norms, opacity = positions[good], vectors[good], norms[good], opacity[good]

    # Make the head wings separate in the current view while keeping their
    # vertices in XYZ data coordinates. Account for unequal axis spans.
    limits = np.asarray(ax.get_w_lims()).reshape(3, 2)
    low, high = limits.min(axis=1), limits.max(axis=1)
    end_wall = np.where(vectors >= 0, high, low)
    wall_fraction = np.divide(end_wall - positions, vectors,
                              out=np.full(vectors.shape, np.inf), where=vectors != 0)
    vectors = vectors * np.clip(wall_fraction.min(axis=1), 0., 1.)[:, None]
    span = np.maximum(np.abs(np.diff(limits, axis=1)[:, 0]), np.finfo(float).eps)
    scale = np.asarray(ax.get_box_aspect()) / span
    elevation, azimuth = np.deg2rad((ax.elev, ax.azim))
    view = np.array([np.cos(elevation) * np.cos(azimuth),
                     np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    plot_vectors = vectors * scale
    lengths = np.linalg.norm(plot_vectors, axis=1)
    side = np.cross(plot_vectors, view)
    side_length = np.linalg.norm(side, axis=1)
    parallel = side_length <= 1e-8 * lengths
    if np.any(parallel):
        fallback = np.eye(3)[np.argmin(np.abs(plot_vectors[parallel]), axis=1)]
        side[parallel] = np.cross(plot_vectors[parallel], fallback)
        side_length[parallel] = np.linalg.norm(side[parallel], axis=1)
    wing_scale = np.divide(0.14 * lengths, side_length, out=np.zeros_like(lengths),
                           where=side_length > 0)
    wing = (side * wing_scale[:, None]) / scale
    tip = positions + vectors
    head_base = tip - 0.30 * vectors

    # One polyline per arrow reduces projection overhead relative to three
    # separate shaft/head segments while preserving a clear directional tip.
    arrows = np.clip(np.stack((positions, tip, head_base + wing, tip, head_base - wing), axis=1),
                     low, high)
    cmap = cm.get_cmap('viridis')
    colors = cmap(normalization(norms))
    colors[:, 3] = np.clip(opacity, 0, 1)
    collection = _Arrow3DCollection(arrows, colors=colors, linewidths=0.65,
                                    cmap=cmap, norm=normalization)
    if len(arrows):
        ax.add_collection3d(collection)
    return collection
