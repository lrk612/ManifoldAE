"""FHN 数据入口与螺旋核检查，无需 CUDA 或磁盘上的完整轨迹。"""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from data import fhn, pde
from pde.run import SYSTEMS


class FHNTests(unittest.TestCase):
    def test_dataset_and_split(self):
        self.assertIn('fhn', SYSTEMS)
        # 用帧号代替全场，检查实际请求的形状和各段的时间边界。
        frames = torch.arange(5632, dtype=torch.float32)[:, None]
        with patch.object(pde, '_read', return_value=frames) as read:
            ds = pde.load_data('fhn')
        read.assert_called_once_with(pde.RAW / 'fhn.npy', (5632, 2, 128, 128))
        self.assertEqual(ds['field_shape'], (2, 128, 128))
        self.assertEqual(ds['dt'], .1)
        for part, start, stop in [('train', 0, 4096), ('val', 4096, 4608), ('test', 4608, 5632)]:
            torch.testing.assert_close(ds[part][0], frames[start:stop])
        torch.testing.assert_close(ds['diffusion_train'], frames[:4096])

    def test_four_cores(self):
        # 将核心移到周期边界，检查跨边界的绕数也能正确计入。
        x = fhn.initial_state()
        fields = np.stack([x, np.roll(x, (32, 32), axis=(1, 2))])
        weak, residual, cores = fhn.pattern_metrics(fields)
        np.testing.assert_array_equal(cores, [[2, 2], [2, 2]])
        self.assertGreater(weak, .1)
        self.assertGreater(residual, .5)

    def test_reject_planar_wave(self):
        # 周期行波在两个方向上均可变化，但只有一个独立的空间方向。
        i, j = np.indices((128, 128))
        phase = 2 * np.pi * ((i + j) / 128 - np.arange(16)[:, None, None] / 16)
        wave = np.stack([np.cos(phase), np.sin(phase)], axis=1)
        with self.assertRaises(ValueError):
            fhn.verify_pattern(wave, len(wave) * fhn.FRAME_DT)


if __name__ == '__main__':
    unittest.main()
