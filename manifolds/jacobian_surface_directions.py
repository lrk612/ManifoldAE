"""Local unit perturbations for the 2D manifolds in the 3D observation chart."""

import numpy as np
from scipy.spatial import cKDTree


def _unit(vectors):
    lengths = np.linalg.norm(vectors, axis=-1)
    unit = np.divide(vectors, lengths[..., None], out=np.zeros_like(vectors),
                     where=lengths[..., None] > 1e-12)
    return unit, lengths


def _pack(points, normal, tangent, valid, ambiguous):
    return np.stack((normal, tangent), axis=1).astype(points.dtype, copy=False), valid, ambiguous


def _sphere(points, time):
    normal, radius = _unit(points)
    tangent, horizontal_radius = _unit(np.stack((-points[:, 1], points[:, 0],
                                                 np.zeros(len(points))), axis=1))
    # Longitude is unspecified at either pole. The x axis is tangent there.
    pole = horizontal_radius <= 1e-12
    tangent[pole] = (1, 0, 0)
    valid = (radius > 1e-12) & (time > 0)
    return _pack(points, normal, tangent, valid, pole | ~valid)


def _torus(points, time):
    # The nearest torus section has the same azimuth as the particle. The
    # center of its tube lies a distance t from the z axis (major radius 1).
    xy, rho = _unit(points[:, :2])
    tube, distance_to_axis_circle = _unit(np.stack((rho - time, points[:, 2]), axis=1))
    normal = np.column_stack((xy * tube[:, :1], tube[:, 1]))
    tangent = np.column_stack((-xy[:, 1], xy[:, 0], np.zeros(len(points))))
    valid = (rho > 1e-12) & (distance_to_axis_circle > 1e-12) & (time > 0)
    return _pack(points, normal, tangent, valid, ~valid)


def _chart_provider(samples, tangent, normal, separated_candidates, *,
                    query_axes=(0, 1, 2), ambiguity_samples=None, orient_to_particle=False):
    """Match against the clean chart at scale t and mark competing patches."""
    tree = cKDTree(samples[:, query_axes])
    if ambiguity_samples is None:
        ambiguity_samples = np.arange(len(samples))
    ambiguity_tree = cKDTree(samples[ambiguity_samples][:, query_axes])
    candidate_count = min(16, len(ambiguity_samples))

    def provider(points, time):
        coordinates = points / time if time > 0 else np.zeros_like(points)
        distance, best = tree.query(coordinates[:, query_axes])
        normal_at_point = normal[best].copy()
        tangent_at_point = tangent[best]
        if orient_to_particle:
            residual = coordinates - samples[best]
            flip = np.einsum('ni,ni->n', residual, normal_at_point) < 0
            normal_at_point[flip] *= -1

        # Use nearby candidates that come from separated chart patches, not
        # the adjacent grid samples on the same sheet. The tolerance applies
        # in clean coordinates and increases modestly in noisier frames.
        alternatives, grid_index = ambiguity_tree.query(coordinates[:, query_axes], k=candidate_count)
        if candidate_count == 1:
            alternatives, grid_index = alternatives[:, None], grid_index[:, None]
        ids = ambiguity_samples[grid_index]
        tolerance = 0.015 + min(0.05, 0.02 * (1 - time) / max(time, 0.01))
        competing = separated_candidates(best, ids)
        ambiguous = np.any(competing & (alternatives <= distance[:, None] + tolerance), axis=1)
        valid = (np.linalg.norm(normal_at_point, axis=1) > 0) & (time > 0)
        return _pack(points, normal_at_point, tangent_at_point, valid, ambiguous | ~valid)

    return provider


def _profile_provider(system):
    # Both dataset generators store [profile x, extrusion, profile y].
    if system == 's_curve':
        angle = np.linspace(-1.5 * np.pi, 1.5 * np.pi, 2049)
        x, z = np.sin(angle), np.sign(angle) * (np.cos(angle) - 1)
        dx, dz = np.cos(angle), -np.sign(angle) * np.sin(angle)
    else:
        angle = np.linspace(1.5 * np.pi, 4.5 * np.pi, 2049)
        scale = 1 / (4.5 * np.pi)
        x, z = scale * angle * np.cos(angle), scale * angle * np.sin(angle)
        dx, dz = np.cos(angle) - angle * np.sin(angle), np.sin(angle) + angle * np.cos(angle)
    zeros = np.zeros_like(angle)
    samples = np.column_stack((x, zeros, z))
    tangent, _ = _unit(np.column_stack((dx, zeros, dz)))
    normal = np.column_stack((-tangent[:, 2], zeros, tangent[:, 0]))

    def separated(best, ids):
        return np.abs(angle[ids] - angle[best, None]) > 0.6

    return _chart_provider(samples, tangent, normal, separated, query_axes=(0, 2),
                           ambiguity_samples=np.arange(0, len(samples), 8))


def _periodic_provider(dataset):
    system = dataset.system
    u = np.linspace(0, 2 * np.pi, 192, endpoint=False)
    if system == 'mobius':
        v = np.linspace(-0.5, 0.5, 65)
    else:
        v = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    u, v = np.meshgrid(u, v, indexing='ij')
    u, v = u.reshape(-1), v.reshape(-1)
    cu, su = np.cos(u), np.sin(u)
    ch, sh = np.cos(u / 2), np.sin(u / 2)
    if system == 'mobius':
        # Match the [x, z, y] order of generate_mobius_data.
        radius = 1 + v * ch
        dr_du = -0.5 * v * sh
        samples = np.column_stack((radius * cu, v * sh, radius * su))
        du = np.column_stack((dr_du * cu - radius * su, 0.5 * v * ch,
                              dr_du * su + radius * cu))
        dv = np.column_stack((ch * cu, sh, ch * su))
    else:
        from .datasets import klein_embedding

        # Differentiate the same three-coordinate view used by the renderer.
        samples = klein_embedding(u, v)[:, :3]
        sv, cv = np.sin(v), np.cos(v)
        radius = 2 + cv
        du = np.column_stack((-radius * su, radius * cu, -0.5 * sh * sv)) / 3
        dv = np.column_stack((-sv * cu, -sv * su, ch * cv)) / 3
    tangent, _ = _unit(du)
    normal, _ = _unit(np.cross(du, dv))

    def separated(best, ids):
        delta_u = np.abs(u[ids] - u[best, None])
        # The chart identification wraps u by 2pi and reverses v.
        across_seam = delta_u > np.pi
        delta_u = np.minimum(delta_u, 2 * np.pi - delta_u)
        delta_v = np.abs(np.where(across_seam, -v[ids], v[ids]) - v[best, None])
        if system == 'klein':
            delta_v = np.minimum(delta_v % (2 * np.pi), (-delta_v) % (2 * np.pi))
        width_separation = 0.35 if system == 'mobius' else 0.65
        return (delta_u > 0.55) | (delta_v > width_separation)

    # A coarser grid for competing patches gives separated sheets a chance
    # to appear among the near candidates, even at a tight self-intersection.
    jump = 4 if system == 'klein' else 2
    coarse = np.arange(len(samples)).reshape(192, -1)[::jump, ::jump].reshape(-1)
    return _chart_provider(samples, tangent, normal, separated, ambiguity_samples=coarse,
                           orient_to_particle=True)


def make_surface_directions(dataset, ground_truth):
    """Select a surface provider. Its directions are ordered normal, tangent."""
    system = dataset.system
    if system == 'sphere':
        return (_sphere, ('Outward normal', 'Azimuth tangent'),
                'Sphere: outward radial normal and tangent along increasing azimuth.')
    if system == 'torus':
        return (_torus, ('Tube normal', 'Azimuth tangent'),
                'Torus: outward tube normal at the closest torus section and increasing azimuth tangent.')
    if system in ('s_curve', 'swiss'):
        return (_profile_provider(system), ('Surface normal', 'Profile tangent'),
                'Nearest point on the scaled profile. The tangent follows its increasing parameter and '
                'the normal is tangent cross the extrusion axis. The second tangent is along the extrusion.')
    if system == 'klein':
        return (_periodic_provider(dataset), ('3D view normal', '3D view loop tangent'),
                'Projected 4D Klein surface in its first three coordinates. The tangent follows '
                'increasing u. Overlapping view branches are marked ambiguous.')
    if system == 'mobius':
        return (_periodic_provider(dataset), ('Local sheet normal', 'Loop tangent'),
                'Nearest sample of the scaled parameterized sheet. The tangent follows increasing u and '
                'the sheet normal is oriented toward the particle. Nearly tied separated patches are marked ambiguous.')
    raise ValueError(f'No 3D surface directions for {system!r}.')
