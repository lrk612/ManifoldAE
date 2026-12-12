"""Analytic curves and surfaces with a fixed orthogonal observation map."""

from operator import index

import numpy as np
import torch


KLEIN_DT = .04
KLEIN_TRANSVERSE_SPEED = .75


class ManifoldDataset:
    def __init__(self, system, theta_0=0.0, n_steps=100, seed=42, high_dim=256, noise=0.01):
        self.theta_0 = theta_0
        self.system = system
        self.n_steps = n_steps
        self.seed = seed
        self.high_dim = high_dim
        self.noise = noise
        self.low_dim = 2 if system in ['circle', 'spiral'] else 3
        if system == 'klein':
            self.low_dim = 4
            self.intrinsic_dim = 2
            self.trajectory_dt = KLEIN_DT

        # 固定随机种子以生成固定的投影矩阵
        self.rng = np.random.RandomState(seed)
        self.projection_matrix = self._generate_projection_matrix()

        self.generate_manifold_data = {
            'circle': generate_circle_data,
            'spiral': generate_spiral_data,
            's_curve': generate_s_curve_data,
            'sphere': generate_sphere_data,
            'swiss': generate_swiss_data,
            'torus': generate_torus_data,
            'mobius': generate_mobius_data,
            'klein': generate_klein_data,
            'trefoil': generate_trefoil_data,
        }[system].__get__(self)  # 绑定方法到实例

    def _generate_projection_matrix(self):
        if self.high_dim < self.low_dim:
            raise ValueError("The observation dimension must fit all native coordinates.")
        basis, _ = np.linalg.qr(self.rng.randn(self.high_dim, self.low_dim))
        return basis.astype(np.float32)

    def project_up(self, data_low):
        return data_low @ self.projection_matrix.T

    def project_down(self, data_high):
        return data_high @ self.projection_matrix

    def jacobian_direction_provider(self, ground_truth):
        """Provide the two local input directions and their labels for plotting."""
        if self.system in ('circle', 'spiral', 'trefoil'):
            from .jacobian_curve_directions import make_curve_directions
            return make_curve_directions(self, ground_truth)
        from .jacobian_surface_directions import make_surface_directions
        return make_surface_directions(self, ground_truth)

    def get_trajectories(self, *, n_trajectories=None, frames_per_trajectory=None, seed=None):
        """Return (lifted tracks, 4D tracks) as tuples of ordered Klein tensors.

        Each tuple entry is one trajectory. By default the sum of their lengths
        is n_steps+1. To obtain longer tracks, pass frames_per_trajectory. A
        different seed changes the initial states and noise using the same lift.
        """
        if self.system != 'klein':
            raise ValueError('This trajectory interface is defined for the Klein dataset.')
        seed = self.seed if seed is None else seed
        low = _klein_tracks(self.n_steps, self.theta_0, seed, n_trajectories, frames_per_trajectory)
        if self.noise:
            rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
            for track in low:
                track += self.noise * rng.standard_normal(track.shape)
        high = tuple(torch.from_numpy(self.project_up(track)) for track in low)
        return high, tuple(torch.from_numpy(track) for track in low)

    def get_full_data(self):
        """Return shuffled observations, their native coordinates, and native points in draw order."""
        if self.system == 'klein':
            high_tracks, low_tracks = self.get_trajectories()
            high_data, low_data = torch.cat(high_tracks), torch.cat(low_tracks)
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, 2]))
            indices = rng.permutation(len(low_data))
            return high_data[indices], low_data[indices], low_data

        low = self.generate_manifold_data()
        # Draw noise unconditionally so its amplitude does not change the shuffle.
        low += self.noise * self.rng.randn(*low.shape)
        shuffled = low[self.rng.permutation(len(low))]
        return torch.from_numpy(self.project_up(shuffled)), torch.from_numpy(shuffled), torch.from_numpy(low)


def generate_circle_data(self):
    theta = self.theta_0 + np.arange(self.n_steps + 1) * (2 * np.pi / 100 * np.sqrt(3))
    return np.stack((np.cos(theta), np.sin(theta)), axis=1).astype(np.float32)


def generate_sphere_data(self):
    z = np.linspace(-1., 1., self.n_steps + 1)
    radius = np.sqrt(np.clip(1 - z ** 2, 0, 1))
    theta = self.theta_0 + np.arange(len(z)) * (2 * np.pi / 100 * np.sqrt(3))
    return np.stack((radius * np.cos(theta), radius * np.sin(theta), z), axis=1).astype(np.float32)


def generate_torus_data(self):
    theta = self.theta_0 + np.arange(self.n_steps + 1) * (30 * np.pi / self.n_steps)
    phi = np.sqrt(3) * theta
    radius = 1.0 + .5 * np.cos(phi)
    return np.stack((radius * np.cos(theta), radius * np.sin(theta), .5 * np.sin(phi)), axis=1).astype(np.float32)


def generate_mobius_data(self):
    u = np.linspace(0., 2 * np.pi, self.n_steps + 1)
    v = .5 * np.sin(50 * u)
    radius = 1 + v * np.cos(u / 2)
    return np.stack((radius * np.cos(u), v * np.sin(u / 2), radius * np.sin(u)), axis=1).astype(np.float32)


def generate_spiral_data(self):
    theta = np.linspace(0., 4 * np.pi, self.n_steps + 1)
    x = theta * np.cos(theta) + .1 * self.rng.randn(len(theta))
    y = theta * np.sin(theta) + .1 * self.rng.randn(len(theta))
    self.jacobian_spiral_scale = 1. / np.array([np.abs(x).max(), np.abs(y).max()])
    return (np.stack((x, y), axis=1) * self.jacobian_spiral_scale).astype(np.float32)


def generate_s_curve_data(self):
    t = 2 * self.rng.rand(self.n_steps + 1) - 1
    theta = 1.5 * np.pi * t
    y = np.sign(theta) * (np.cos(theta) - 1)
    z = 2 * self.rng.rand(len(t)) - 1
    return np.stack((np.sin(theta), z, y), axis=1).astype(np.float32)


def generate_swiss_data(self):
    phi = self.rng.rand(self.n_steps + 1) * (3 * np.pi) + 1.5 * np.pi
    radius = phi / (4.5 * np.pi)
    z = 2 * self.rng.rand(len(phi)) - 1
    return np.stack((radius * np.cos(phi), z, radius * np.sin(phi)), axis=1).astype(np.float32)


def generate_trefoil_data(self):
    angle = self.rng.rand(self.n_steps + 1) * 2 * np.pi
    self.trefoil_angles = angle
    x = np.sin(angle) + 2 * np.sin(2 * angle)
    y = np.cos(angle) - 2 * np.cos(2 * angle)
    z = -np.sin(3 * angle)
    self.jacobian_trefoil_center = np.array([x.mean(), y.mean(), z.mean()])
    points = np.stack((x, y, z), axis=1) - self.jacobian_trefoil_center
    self.jacobian_trefoil_scale = 1. / np.abs(points).max()
    return (points * self.jacobian_trefoil_scale).astype(np.float32)


def klein_embedding(u, v):
    """归一化的四维嵌入，满足 (u + 2π, v) ~ (u, -v)。"""
    u, v = np.broadcast_arrays(u, v)
    radius = 2 + np.cos(v)
    width = np.sin(v)
    return np.stack((radius * np.cos(u), radius * np.sin(u),
                     width * np.cos(u / 2), width * np.sin(u / 2)), axis=-1) / 3


def _klein_tracks(n_steps, theta_0, seed, n_trajectories=None, frames_per_trajectory=None):
    count = index(n_steps) + 1
    if count < 1:
        raise ValueError('n_steps must be nonnegative.')
    if n_trajectories is None:
        n_trajectories = 16 if frames_per_trajectory is not None else min(16, max(1, count // 2))
    n_trajectories = index(n_trajectories)
    if n_trajectories < 1:
        raise ValueError('n_trajectories must be positive.')
    if frames_per_trajectory is None:
        if n_trajectories > count:
            raise ValueError('Provide frames_per_trajectory or use at most n_steps+1 trajectories.')
        length, remainder = divmod(count, n_trajectories)
        lengths = [length + (i < remainder) for i in range(n_trajectories)]
    else:
        length = index(frames_per_trajectory)
        if length < 1:
            raise ValueError('frames_per_trajectory must be positive.')
        lengths = [length] * n_trajectories

    rng = np.random.default_rng(seed)
    u_initial = theta_0 + (2 * np.pi / n_trajectories) * (np.arange(n_trajectories) + rng.random(n_trajectories))
    # 初始轨迹按沿流不变的 v - 2a sin(u/2) 分层取样，覆盖横截面。
    transverse = (2 * np.pi / n_trajectories) * (rng.permutation(n_trajectories) + rng.random(n_trajectories))
    tracks = []
    for u0, offset, length in zip(u_initial, transverse, lengths):
        # du/dt=1, dv/dt=a cos(u/2)。用未折回的 u 保持扭接连续。
        u = u0 + KLEIN_DT * np.arange(length)
        v = offset + 2 * KLEIN_TRANSVERSE_SPEED * np.sin(u / 2)
        tracks.append(klein_embedding(u, v).astype(np.float32))
    return tracks


def generate_klein_data(self):
    """生成 n_steps+1 个按轨迹排列的干净 Klein 四维点。"""
    return np.concatenate(_klein_tracks(self.n_steps, self.theta_0, self.seed))
