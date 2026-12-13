"""检查两条训练路径实际传入编码器的扩散时间和加噪样本。"""

import unittest
from unittest.mock import patch

import torch

from core import phase1, phase2
from core.model import MoE_BottleneckNet
from timeseries.train import losses


class SharedTimeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.model = MoE_BottleneckNet(7, intrinsic_dim=2, n_experts=4)
        self.base = self.model.autoencoder

    def check_batches(self, calls, sizes, shared):
        self.assertEqual([len(c.args[1]) for c in calls], sizes)
        times = []
        for call in calls:
            noisy, t = call.args
            self.assertEqual(t.shape, (len(noisy), 1))
            self.assertEqual(t.unique().numel() == 1, shared)
            self.assertTrue((t >= (.4 if shared else .01)).all() and (t <= .99).all())
            # 干净输入全为零。即使共享时间，每个样本仍应有自己的噪声。
            self.assertEqual(noisy.unique(dim=0).size(0), len(noisy))
            times.append(t[0, 0].item())
        self.assertGreater(len(set(times)), 1)

    def test_manifold_and_pde(self):
        x = torch.zeros(19, 7)
        with patch.object(self.base, 'encode', wraps=self.base.encode) as encode:
            phase1.train(x, self.base, n_epochs=1, batch_size=8)
            self.check_batches(encode.call_args_list, [8, 8, 3], shared=False)
            encode.reset_mock()
            phase2.train(x, self.model, n_epochs=1, batch_size=8, t_speciation=.4)
            self.check_batches(encode.call_args_list, [8, 8, 3], shared=True)

    def test_timeseries(self):
        x = torch.zeros(8, 7)
        for ts in (None, .4):
            model = self.base if ts is None else self.model
            with patch.object(self.base, 'encode', wraps=self.base.encode) as encode:
                for _ in range(3):
                    losses(model, x, ts)
                self.check_batches(encode.call_args_list, [8, 8, 8], shared=ts is not None)

    def test_time_only_routing(self):
        # 两个时段各自只选一个专家。混在一起计算时有均衡收益，分开时为零。
        gate = self.model.moe
        a, b = torch.eye(2).repeat_interleave(8, dim=0).chunk(2)
        mixed = sum(gate.compute_gate_loss(torch.cat([a, b])))
        same_time = sum(gate.compute_gate_loss(a)) / 2 + sum(gate.compute_gate_loss(b)) / 2
        torch.testing.assert_close(mixed, -torch.log(torch.tensor(2.)))
        self.assertEqual(same_time.item(), 0.)
