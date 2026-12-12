"""Local normal and tangent perturbations for curve datasets."""

import numpy as np


def _circle_directions(points, time):
    radii = np.hypot(points[:, 0], points[:, 1])
    valid = radii > 0
    radial = np.divide(points, radii[:, None], out=np.zeros_like(points), where=valid[:, None])
    tangent = np.stack((-radial[:, 1], radial[:, 0]), axis=1)
    return np.stack((radial, tangent), axis=1), valid, radii <= 1e-8


def make_curve_directions(dataset, ground_truth):
    """The circle uses its radial normal and counterclockwise tangent."""
    if dataset.system != 'circle':
        raise ValueError(f'Unsupported curve geometry: {dataset.system}')
    return (_circle_directions, ('Radial', 'Tangential'),
            'Outward radius and counterclockwise tangent of the circle')
