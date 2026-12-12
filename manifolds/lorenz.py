"""Generate the Lorenz-63 reference data and orthogonal observation map."""

import numpy as np
import torch
from scipy.spatial import cKDTree


def generate_training_data():
    """每条轨迹独立积分；用相同的正交观测映射保留状态信息。"""
    from scipy.integrate import solve_ivp

    def rhs(_, state):
        x, y, z = state
        return 10 * (y - x), x * (28 - z) - y, x * y - (8 / 3) * z

    rng = np.random.default_rng(20261207)
    dt = .01
    times = 20. + dt * np.arange(2000)
    trajectories = []
    initial_states = rng.uniform([-16, -16, 12], [16, 16, 40], size=(26, 3))
    for initial in initial_states[:16]:
        run = solve_ivp(rhs, (0., times[-1]), initial, t_eval=times, method='DOP853',
                        rtol=1e-10, atol=1e-12)
        if not run.success or run.y.shape != (3, len(times)):
            raise RuntimeError(run.message)
        trajectories.append(run.y.T)
    train = np.stack(trajectories)
    mean = train.mean(axis=(0, 1))
    scale = train.std(axis=(0, 1))
    projection, _ = np.linalg.qr(rng.normal(size=(64, 3)))
    states = torch.as_tensor((train - mean) / scale, dtype=torch.float32)
    projection = torch.as_tensor(projection, dtype=torch.float32)
    return {"train": states @ projection.T, "train_xyz": states, "projection": projection}


class LorenzDataset:
    high_dim = 64
    system = 'lorenz'

    def __init__(self, seed=1):
        data = generate_training_data()
        self.projection_matrix = data['projection'].numpy()
        self.trajectories = data['train_xyz'].numpy()
        points = data['train'].reshape(-1, self.high_dim)
        states = self.trajectories.reshape(-1, 3)
        # 两个训练阶段和分化时刻估计共用 5,000 个观测。
        take = np.random.default_rng(seed).choice(len(points), size=5000, replace=False)
        self.high, self.low = points[take], torch.from_numpy(states[take])

    def get_full_data(self):
        return self.high, self.low, self.low

    def project_up(self, points):
        return points @ self.projection_matrix.T

    def project_down(self, points):
        return points @ self.projection_matrix

    def jacobian_direction_provider(self, _):
        # 方向只用于绘图。用已排序轨迹的时间差分估计流向，避免假定光滑曲面法线。
        points = self.trajectories.reshape(-1, 3)
        motion = np.gradient(self.trajectories, axis=1).reshape(-1, 3)
        length = np.linalg.norm(motion, axis=1, keepdims=True)
        motion = np.divide(motion, length, out=np.zeros_like(motion), where=length > 1e-8)
        tree = cKDTree(points)

        def directions(positions, time):
            coordinates = positions / time
            distance, neighbors = tree.query(coordinates, k=8)
            index = neighbors[:, 0]
            flow = motion[index]
            displacement = coordinates - points[index]
            transverse = displacement - np.sum(displacement * flow, axis=1, keepdims=True) * flow
            fallback = np.eye(3, dtype=positions.dtype)[np.argmin(np.abs(flow), axis=1)]
            fallback -= np.sum(fallback * flow, axis=1, keepdims=True) * flow
            short = np.linalg.norm(transverse, axis=1) < 1e-5
            transverse[short] = fallback[short]
            transverse /= np.linalg.norm(transverse, axis=1, keepdims=True)
            valid = length[index, 0] > 1e-8
            alignment = np.einsum('nd,nkd->nk', flow, motion[neighbors])
            tolerance = .015 + min(.05, .02 * (1 - time) / time)
            uncertain = np.any((alignment < .9) & (distance <= distance[:, :1] + tolerance), axis=1)
            return np.stack([flow, transverse], axis=1), valid, uncertain

        return (directions, ('Along Lorenz flow', 'Transverse to flow'),
                'Nearest ordered training trajectory state at x_t / t. Flow from temporal differences. '
                'Transverse direction is the orthogonal component of the offset to the trajectory; '
                'uses a perpendicular coordinate direction when that component vanishes.')
