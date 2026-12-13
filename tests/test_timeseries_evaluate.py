"""用小型 CPU 数据检查全测试集指标、端点顺序和三种采样输出。"""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
import torch

from core.model import MoE_BottleneckNet
from pde.evaluate import reconstruct
from timeseries.evaluate import _measure, decode, evaluate
from timeseries.temporal import TemporalNet


class TimeSeriesEvaluationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1)
        self.model = MoE_BottleneckNet(6, intrinsic_dim=1, n_experts=2).eval()
        self.base = self.model.autoencoder

    @torch.no_grad()
    def test_streaming_reconstruction(self):
        # 逐批汇总，检查首帧与全窗口的统计范围以及不满一批的尾部。
        x = torch.randn(29, 6)
        x[:, :2] *= 4
        ds = SimpleNamespace(name='fixture', test=x, C=2, width=6,
                             stream=lambda test, size: enumerate(test.split(8)))
        full, end = _measure(ds, self.base, self.model, x.device)
        for i, hard in enumerate((None, False, True)):
            net = self.base if hard is None else self.model
            e = (reconstruct(net, x, hard) - x).double().square()
            self.assertAlmostEqual(full[i], e.mean().sqrt().item(), places=6)
            self.assertAlmostEqual(end[i], e[:, :2].mean().sqrt().item(), places=6)

    @torch.no_grad()
    def test_folded_stream(self):
        model = MoE_BottleneckNet(48, intrinsic_dim=2, n_experts=4)
        model.autoencoder = base = TemporalNet(2)
        x = torch.randn(27, 48)
        ds = SimpleNamespace(name='camel', test=x, C=2, width=48,
                             stream=lambda test, size: enumerate(test.split(8)))
        fast = _measure(ds, base, model, x.device)
        ds.name = 'sdwpf'
        ref = _measure(ds, base, model, x.device)
        np.testing.assert_allclose(fast, ref, rtol=1e-6)

    @torch.no_grad()
    def test_temporal_soft_and_top1(self):
        model = MoE_BottleneckNet(48, intrinsic_dim=2, n_experts=4)
        model.autoencoder = base = TemporalNet(2)
        x = torch.randn(9, 48)
        y, gate = decode(x, base, model)
        h = base.encode(.99 * x, x.new_full((len(x), 1), .99))
        predictions = torch.stack([base.decode(expert(h)[0]) for expert in model.moe.experts], dim=1)
        torch.testing.assert_close(y[0], base.decode(h))
        torch.testing.assert_close(y[1], (gate[..., None] * predictions).sum(1))
        torch.testing.assert_close(y[2], predictions[torch.arange(len(x)), gate.argmax(1)])

    def test_cpu_outputs(self):
        x = torch.randn(205, 6)
        ds = SimpleNamespace(name='fixture', test=x, N=1, M=3, C=2, width=6, ids=[27],
                             from_ranks=lambda test, ranks: test[ranks],
                             stream=lambda test, size: [(0, test)],
                             first_trace=lambda: (0, 0, x[:32]))
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as log:
            root = Path(tmp)
            out = root / 'K2D1'
            evaluate(ds, self.base, self.model, .4, x.mean(0), torch.eye(6, 2), root, out)
            self.assertEqual(log.getvalue().count('SCORE fixture '), 3)
            expected = x[torch.linspace(0, len(x) - 1, 192).long()].numpy()
            for folder in (root, out / 'MoE', out / 'MoE_hard'):
                with np.load(folder / 'sampled.npz') as data:
                    np.testing.assert_array_equal(data['gt_high'], expected)
                    self.assertEqual(data['sampled_high'].shape, (192, 6))
                with Image.open(folder / 'trajectories.gif') as gif:
                    self.assertEqual(gif.n_frames, 26)
                for filename in ('sample.png', 'reconstruction.png', 'trajectory_pca.png'):
                    with Image.open(folder / filename) as img:
                        img.verify()
            for filename in ('gate_weights_by_expert.png', 'gate_weights_over_time.png'):
                self.assertEqual((out / 'MoE' / filename).read_bytes(),
                                 (out / 'MoE_hard' / filename).read_bytes())


if __name__ == '__main__':
    unittest.main()
