"""用小型合成数据检验图册学习和几何诊断，无需数据集或模型权重。"""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

ATLAS = Path(__file__).resolve().parents[1] / 'experiments/atlas'
with patch.object(sys, 'path', [str(ATLAS), *sys.path]):
    from core.model import MoE_AE, MoE_BottleneckNet
    from disk import check
    from learn import experts
    from noise import NoiseEncoder, attach, posterior
    from prior import prior


class GraphTests(unittest.TestCase):
    def test_line_cover(self):
        x = np.arange(61, dtype=float)[:, None]
        _, logits, support, z, valid = prior(x, d=1, k=2, nn=2, seed=1)
        np.testing.assert_array_equal(logits.max(1), 0.)
        np.testing.assert_array_equal(support.max(1), 1.)
        self.assertTrue(np.any((support > 0).all(1)))
        np.testing.assert_array_equal(valid, support > 0)
        for k in range(2):
            ids = valid[:, k].astype(bool)
            # 直线的图距离等于真实距离，标准化后 MDS 坐标只差方向。
            s = x[ids, 0]
            expected = (s - s.mean()) / s.std()
            actual = z[ids, k, 0]
            np.testing.assert_allclose(actual, np.sign(actual[-1]) * expected, atol=1e-12)

    def test_insufficient_charts(self):
        x = np.array([0., 1., 10., 11., 20., 21.])[:, None]
        with self.assertRaisesRegex(ValueError, 'connected components'):
            prior(x, d=1, k=2, nn=1, seed=1)


class MeshTests(unittest.TestCase):
    def test_arc_fold_and_cycle(self):
        edges = np.array([[0, 1], [1, 2]])
        logits = np.zeros((3, 1))
        z = np.arange(3.)[:, None]
        self.assertTrue(check(edges, logits, z, 0, 0)['pl_pass'])
        folded = check(edges, logits, z[[0, 2, 1]], 0, 0)
        self.assertEqual((folded['disk'], folded['folds'], folded['pl_pass']), (1, 1, 0))
        self.assertFalse(check(np.vstack([edges, [2, 0]]), logits, z, 0, 0)['disk'])

    def test_chart_entirely_inside_one_face(self):
        # 专家 0 仅在三个重心坐标均 ≥ 1/4 时胜出，不能按顶点标签丢弃整张面。
        tri = np.array([[0, 1, 2]])
        logits = np.c_[np.zeros(3), .25 - np.eye(3)]
        z = np.array([[0., 0.], [1., 0.], [0., 1.]])
        row = check(tri, logits, z, 0, 0)
        self.assertEqual((row['cuts'], row['pieces'], row['pl_pass']), (3, 1, 1))

    def test_shared_edge_cut(self):
        # 两个三角形共用的对角线有两个交点，裁剪后必须分别对齐。
        faces = np.array([[0, 1, 2], [2, 0, 3]])
        z = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
        x = z[:, 0]
        logits = np.c_[np.zeros(4), .25 - x, x - .75]
        row = check(faces, logits, z, 0, 0)
        self.assertEqual((row['cuts'], row['pieces'], row['pl_pass']), (6, 4, 1))

    def test_surface_double_cover(self):
        # 八个同向三角形绕中心两圈，局部无反折，非相邻边仍然重合。
        rim = np.arange(1, 9)
        faces = np.c_[np.zeros(8, dtype=int), rim, np.roll(rim, -1)]
        ring = [[1., 0.], [0., 1.], [-1., 0.], [0., -1.]]
        z = np.array([[0., 0.]] + ring * 2)
        row = check(faces, np.zeros((9, 1)), z, 0, .5)
        self.assertEqual((row['disk'], row['folds'], row['pl_pass']), (1, 0, 0))
        self.assertGreater(row['contacts'], 0)


class ModelTests(unittest.TestCase):
    def test_vectorized_experts(self):
        moe = MoE_AE(bottleneck_dim=5, intrinsic_dim=2, n_experts=3).double()
        h = torch.randn(7, 5, dtype=torch.double, requires_grad=True)
        actual = experts(moe, h)
        expected = tuple(torch.stack(parts, 1) for parts in zip(*(m(h) for m in moe.experts)))
        torch.testing.assert_close(actual, expected)
        params = (h, *moe.experts.parameters())

        def grads(outputs):
            return torch.autograd.grad(sum(y.square().sum() for y in outputs), params)
        torch.testing.assert_close(grads(actual), grads(expected))

    def test_empirical_posterior(self):
        pool = torch.tensor([[0., 0.], [2., -1.], [-1., 3.]], dtype=torch.double)
        t = pool.new_tensor([[0.], [.3], [.7], [.9]])
        x = pool.new_tensor([[1., 2.], [.2, .3], [.5, -.6], [0., 0.]])
        residual = (x[:, None] - t[:, None] * pool) / (1 - t[:, None])
        weights = (-.5 * residual.square().sum(-1)).softmax(1)
        torch.testing.assert_close(posterior(x, t, pool, pool.square().sum(1)), weights @ pool)

    def test_adapter_preserves_clean_features(self):
        model = MoE_BottleneckNet(64)
        x = torch.randn(4, 64)
        t = torch.full((len(x), 1), .99)
        clean = model.autoencoder.encode(x, t)
        noisy = model.autoencoder.encode(x, t / 2)
        adapter = NoiseEncoder(64)
        with torch.no_grad():
            adapter.net[-1].bias.fill_(1.)
        attach(model, adapter.state_dict(), 'cpu')
        self.assertTrue(torch.equal(model.autoencoder.encode(x, t), clean))
        self.assertFalse(torch.equal(model.autoencoder.encode(x, t / 2), noisy))
