"""检查训练集近邻 MLE、专家配置和扩散谱诊断。"""

import unittest

import numpy as np
import torch

from timeseries.dimension import dimensions, pooled_mle, spectra, tail_bends
from timeseries.run import SYSTEMS


class DimensionTests(unittest.TestCase):
    def test_plane(self):
        # 理想去噪器保留前 3 个切向坐标，其余 13 个方向都是法向。
        class Projector(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mask = torch.nn.Parameter((torch.arange(16) < 3).float(), requires_grad=False)

            def forward(self, noisy, time):
                return self.mask * noisy / time

        anchors = torch.randn(64, 16)
        anchors[:, 3:] = 0
        state = torch.get_rng_state()
        values = spectra(Projector(), anchors, anchors=5)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_array_equal(dimensions(values), [3] * 5)

    def test_largest_absolute_gap(self):
        values = np.array([[10., 9., 7., 2., .1], [14., 5., 5., 4., 1.]])
        np.testing.assert_array_equal(dimensions(values), [2, 4])
        # 限定候选维数后重新寻找最大落差，不能简单截断原估计。
        np.testing.assert_array_equal(dimensions(values, max_dim=2), [2, 1])
        np.testing.assert_array_equal(dimensions(values, max_dim=64), [2, 4])

    def test_pooled_mle(self):
        # 直接用全部点对的欧氏距离核对分块计算，包括不足一批的尾部。
        x = np.random.default_rng(1).normal(size=(73, 7))
        r = np.sort(np.linalg.norm(x[:, None] - x[None, :], axis=2), axis=1)[:, 1:]
        expected = [len(x) * (k - 1) / np.log(r[:, k-1:k] / r[:, :k-1]).sum()
                    for k in range(10, 21)]
        np.testing.assert_allclose(pooled_mle(x, block_size=13), expected)
        np.testing.assert_allclose(pooled_mle(np.vstack([x, x[:2]])), expected)
        with self.assertRaises(ValueError):
            pooled_mle(x[:20])

    def test_timeseries_dimensions(self):
        self.assertEqual(set(SYSTEMS), {
            'ausgrid', 'london', 'pedestrian', 'solar', 'traffic',
            'appliances', 'etth1', 'ettm1', 'weather', 'camel', 'sdwpf',
        })
        self.assertEqual(set(SYSTEMS.values()), {(None, 2000, 1000)})

    def test_tail_bend(self):
        # 谱首有很大的落差，谱尾最后八个分量另有一段陡降。
        i = np.arange(120)
        tail = 1 + 2 * i - 1.9 * np.maximum(i - 7.5, 0)
        spectrum = tail[::-1].copy()
        spectrum[0] += 30
        values = spectrum[None]
        np.testing.assert_array_equal(dimensions(values), [119])
        for span in (21, 32, 48, 64):
            np.testing.assert_array_equal(tail_bends(values, span), [8])
        self.assertIsNone(tail_bends(values[:, -21:]))
