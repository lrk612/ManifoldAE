"""Local normal and tangent perturbations for curve datasets."""

import numpy as np
from scipy.spatial.distance import cdist


def _circle_directions(points, time):
    radii = np.hypot(points[:, 0], points[:, 1])
    valid = radii > 0
    radial = np.divide(points, radii[:, None], out=np.zeros_like(points), where=valid[:, None])
    tangent = np.stack((-radial[:, 1], radial[:, 0]), axis=1)
    return np.stack((radial, tangent), axis=1), valid, radii <= 1e-8


def _spiral(scale):
    def location(s):
        return np.stack((s * np.cos(s), s * np.sin(s)), axis=-1) * scale

    def derivative(s):
        return np.stack((np.cos(s) - s * np.sin(s), np.sin(s) + s * np.cos(s)), axis=-1) * scale

    return location, derivative


def _trefoil(center, scale):
    def location(s):
        coords = np.stack((np.sin(s) + 2 * np.sin(2 * s),
                           np.cos(s) - 2 * np.cos(2 * s),
                           -np.sin(3 * s)), axis=-1)
        return (coords - center) * scale

    def derivative(s):
        return np.stack((np.cos(s) + 4 * np.cos(2 * s),
                         -np.sin(s) + 4 * np.sin(2 * s),
                         -3 * np.cos(3 * s)), axis=-1) * scale

    return location, derivative


def _curve_geometry(dataset):
    if dataset.system == 'spiral':
        scale = getattr(dataset, 'jacobian_spiral_scale', None)
        if scale is None:
            raise ValueError('The spiral reference needs the per-axis scales from get_full_data().')
        scale = np.asarray(scale, dtype=np.float64)
        if scale.shape != (2,) or not np.all(np.isfinite(scale) & (scale > 0)):
            raise ValueError('Spiral reference scales must contain two positive finite values.')
        return (*_spiral(scale), 4 * np.pi, False)

    center = getattr(dataset, 'jacobian_trefoil_center', None)
    scale = getattr(dataset, 'jacobian_trefoil_scale', None)
    if center is None or scale is None:
        raise ValueError('The trefoil reference needs the center and scale from get_full_data().')
    center = np.asarray(center, dtype=np.float64)
    scale = float(scale)
    if center.shape != (3,) or not np.isfinite(center).all() or not (0 < scale < np.inf):
        raise ValueError('The trefoil reference needs a finite 3D center and positive finite scale.')
    return (*_trefoil(center, scale), 2 * np.pi, True)


def _refine_parameter(points, coarse_parameter, spacing, period, closed, location, time):
    """Minimize squared distance within a small interval around a grid minimum."""
    lower = coarse_parameter - spacing
    upper = coarse_parameter + spacing
    if not closed:
        lower = np.maximum(lower, 0.)
        upper = np.minimum(upper, period)

    def distance(s):
        residual = points - time * location(s)
        return np.einsum('ni,ni->n', residual, residual)

    # Golden-section search, vectorized over all points. The interval is
    # local, so it does not swap anchors across separate branches.
    fraction = (np.sqrt(5.) - 1.) * .5
    a = upper - fraction * (upper - lower)
    b = lower + fraction * (upper - lower)
    dist_a, dist_b = distance(a), distance(b)
    for _ in range(22):
        keep_left = dist_a <= dist_b
        lower = np.where(keep_left, lower, a)
        upper = np.where(keep_left, b, upper)
        trial = np.where(keep_left, upper - fraction * (upper - lower),
                         lower + fraction * (upper - lower))
        trial_distance = distance(trial)
        a, b = np.where(keep_left, trial, b), np.where(keep_left, a, trial)
        dist_a, dist_b = (np.where(keep_left, trial_distance, dist_b),
                          np.where(keep_left, dist_a, trial_distance))
    s = (upper + lower) * .5
    return s, distance(s)


def _closest_parameters(points, time, grid, grid_points, location, period, closed):
    spacing = grid[1] - grid[0]
    # The global grid gives candidate minima on different branches before local
    # refinement. A single nearest-neighbor query can miss these competitors.
    squared_distance = cdist(points, time * grid_points, metric='sqeuclidean')
    closest = squared_distance.argmin(axis=1)
    parameter, distance = _refine_parameter(points, grid[closest], spacing, period, closed, location, time)

    local_minima = np.ones(squared_distance.shape, dtype=bool)
    local_minima[:, 1:] &= squared_distance[:, 1:] <= squared_distance[:, :-1]
    local_minima[:, :-1] &= squared_distance[:, :-1] <= squared_distance[:, 1:]
    if closed:
        local_minima[:, 0] &= squared_distance[:, 0] <= squared_distance[:, -1]
        local_minima[:, -1] &= squared_distance[:, -1] <= squared_distance[:, 0]
    separation = np.abs(np.arange(len(grid), dtype=np.int16) -
                        closest.astype(np.int16)[:, None])
    if closed:
        separation = np.minimum(separation, len(grid) - separation)
    competing = local_minima & (separation * spacing >= .25)
    rows = np.flatnonzero(competing.any(axis=1))
    ambiguous = np.zeros(len(points), dtype=bool)
    if len(rows):
        squared_distance[~competing] = np.inf
        other = squared_distance[rows].argmin(axis=1)
        alt_parameter, alt_distance = _refine_parameter(
            points[rows], grid[other], spacing, period, closed, location, time)
        # Under the forward isotropic Gaussian noise model, a squared-distance
        # gap within this threshold gives the two branches comparable likelihood.
        margin = 2 * (1. - time) ** 2 * np.log(2.)
        ambiguous[rows] = np.abs(distance[rows] - alt_distance) <= margin
        better = alt_distance < distance[rows]
        parameter[rows[better]] = alt_parameter[better]
    return parameter, ambiguous


def _knot_normal(points, reference, tangent):
    residual = points - reference
    normal = residual - np.einsum('ni,ni->n', residual, tangent)[:, None] * tangent
    length = np.linalg.norm(normal, axis=1)
    near_curve = length <= 1e-6
    if np.any(near_curve):
        # At a point on the curve, choose an axis farthest from tangency and
        # project it into the normal plane. Mark these arrows as ambiguous.
        axis = np.eye(3)[np.argmin(np.abs(tangent[near_curve]), axis=1)]
        basis = tangent[near_curve]
        normal[near_curve] = axis - np.einsum('ni,ni->n', axis, basis)[:, None] * basis
        length[near_curve] = np.linalg.norm(normal[near_curve], axis=1)
    return normal / length[:, None], near_curve


def make_curve_directions(dataset, ground_truth):
    """Return a per-frame direction callback, direction labels, and geometry definition.

    The callback returns N x 2 x dimension directions, followed by N-element
    validity and ambiguity masks. The first direction is normal, the second
    tangent. `ground_truth` is accepted for the common provider factory interface.
    """
    if dataset.system == 'circle':
        return (_circle_directions, ('Radial', 'Tangential'),
                'Outward radius and counterclockwise tangent of the circle')
    if dataset.system not in ('spiral', 'trefoil'):
        raise ValueError(f'Unsupported curve geometry: {dataset.system}')
    location, derivative, period, closed = _curve_geometry(dataset)
    grid = np.linspace(0., period, 256, endpoint=not closed)
    grid_points = location(grid)
    spiral = dataset.system == 'spiral'

    def provider(points, time):
        time = float(time)
        if not np.isfinite(time) or not 0 <= time <= 1:
            raise ValueError('The curve reference requires a sampling time between zero and one.')
        coordinates = np.asarray(points, dtype=np.float64)
        if coordinates.shape != (len(points), grid_points.shape[1]) or not np.isfinite(coordinates).all():
            raise ValueError('Curve direction queries must be finite in the original dataset coordinates.')
        if time == 0:
            return (np.zeros((len(points), 2, coordinates.shape[1]), dtype=points.dtype),
                    np.zeros(len(points), dtype=bool), np.ones(len(points), dtype=bool))
        parameter, ambiguous = _closest_parameters(
            coordinates, time, grid, grid_points, location, period, closed)
        tangent = derivative(parameter)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        if spiral:
            normal = np.stack((tangent[:, 1], -tangent[:, 0]), axis=1)
        else:
            normal, near_curve = _knot_normal(coordinates, time * location(parameter), tangent)
            ambiguous |= near_curve
        return (np.stack((normal, tangent), axis=1).astype(points.dtype, copy=False),
                np.ones(len(points), dtype=bool), ambiguous)

    definition = ('Clockwise normal of the fitted spiral tangent'
                  if spiral else 'Displacement projected into the trefoil normal plane')
    return (provider, ('Normal', 'Tangential'),
            f'{definition}, with tangent at the nearest point on the time-scaled reference curve')
