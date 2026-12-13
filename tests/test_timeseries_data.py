"""检查时间划分、延迟窗口、逐站筛选和冻结的全局去噪器。"""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from core.model import MoE_BottleneckNet
from timeseries.filtering import screen, select_sites
from timeseries.series import Segments, Series
from timeseries.temporal import TemporalNet
from timeseries.train import losses


class TimeSeriesDataTests(unittest.TestCase):
    def load(self, name, x):
        with tempfile.TemporaryDirectory() as root:
            np.savez(Path(root) / f'{name}.npz', x=x, nodes=np.arange(x.shape[1]))
            return Series(name, 'cpu', root)

    def test_delay_windows(self):
        x = np.arange(600, dtype='f').reshape(300, 2, 1)
        x[50, 0] = np.nan
        ds = self.load('traffic', x)
        # 每个节点单独开窗，缺测影响本节点的 24 个训练窗口。
        self.assertEqual([len(part) for part in (ds.train, ds.val, ds.test)],
                         [2*(210-23)-24, 2*(30-23), 2*(60-23)])
        self.assertFalse(((ds.train >= 50) & (ds.train < 74)).any())
        train = x[:210, 0, 0].astype(float)
        expected = (x[240:264, 0, 0][::-1].astype(float) - np.nanmean(train)) / np.nanstd(train)
        np.testing.assert_allclose(ds.from_ranks(ds.test, [0])[0], expected, atol=1e-6)
        self.assertEqual(ds.first_trace()[:2], (0, 263))

    def test_single_frame(self):
        x = np.arange(60, dtype='f').reshape(20, 1, 3)
        x[2, 0, 0] = np.nan
        x[18, 0, 1] = np.nan
        ds = self.load('weather', x)
        self.assertEqual((len(ds.train), len(ds.val), len(ds.test)), (13, 2, 3))
        train = np.delete(x[:14, 0], 2, axis=0)
        expected = (x[[16, 17, 19], 0] - train.mean(0)) / train.std(0)
        np.testing.assert_allclose(ds.get(ds.test), expected, atol=1e-6)

    def test_no_test_data_in_screen(self):
        x = np.tile(np.arange(300, dtype='f')[:, None, None] % 2, (1, 5, 1))
        x[::2, 0] = np.nan
        x[210:240, 1] *= 6
        x[240:, 2] *= 100
        keep, reasons = screen('traffic', x, 24)
        np.testing.assert_array_equal(keep, [2, 3, 4])
        self.assertEqual(list(reasons[:2]), ['no_train_window', 'scale_change'])
        np.testing.assert_array_equal(screen('solar', x, 24)[0], [1, 2, 3, 4])

    def test_whole_site_filter(self):
        profiles = np.tile([1., -1., 1.], (8, 2, 1))
        profiles[0, 0] = [0., 0., 0.]
        profiles[1, :, 0] = .05
        profiles[2, 0, 0] = .001
        keep, reasons = select_sites('sdwpf', profiles, np.full((8, 2), np.nan))
        np.testing.assert_array_equal(keep, np.arange(3, 8))
        self.assertEqual(list(reasons[:3]), ['near_constant', 'multiple_low_scales', 'extreme_scale'])

    def test_segment_ranks(self):
        seg = Segments()
        seg.add(0, np.array([0, 1, 2, 4, 5, 8, 9, 10, 11]), 100, 3)
        seg.add(1, np.arange(4), 109, 3)
        seg.finish()
        np.testing.assert_array_equal(seg.positions(np.arange(len(seg))), [102, 107, 108, 111, 112])

    def test_temporal_mixture_gradients(self):
        model = MoE_BottleneckNet(24*2, intrinsic_dim=2, n_experts=4)
        model.autoencoder = TemporalNet(2).requires_grad_(False)
        x = torch.randn(8, 48)
        loss, parts = losses(model, x, .3)
        self.assertEqual(parts.shape, (3,))
        loss.backward()
        self.assertTrue(all(p.grad is None for p in model.autoencoder.parameters()))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.moe.parameters()))


if __name__ == '__main__':
    unittest.main()
