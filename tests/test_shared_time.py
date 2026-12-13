"""检查分层时间、共享时间和单次 Phase 2 中的两条反向路径。"""

import math
import unittest
from unittest.mock import patch

import torch

from core import phase1, phase2
from core.model import MoE_BottleneckNet
from core.packed import PackedExperts
from timeseries.temporal import TemporalNet
from timeseries.train import losses


class SharedTimeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        torch.set_num_threads(1)
        self.model = MoE_BottleneckNet(7, intrinsic_dim=2, n_experts=4)
        self.base = self.model.autoencoder

    def check_batches(self, calls, sizes):
        self.assertEqual([len(c.args[1]) for c in calls], [s for s in sizes for _ in range(2)])
        times = []
        for a, b in zip(calls[::2], calls[1::2]):
            xt, t = a.args
            xs, s = b.args
            # 每一层各取一个时间，整批另取同一个时间。
            edges = torch.linspace(.4, 1, len(t)+1).clamp(max=.99)
            self.assertTrue((t[:, 0] >= edges[:-1]).all() and (t[:, 0] <= edges[1:]).all())
            self.assertEqual(s.unique().numel(), 1)
            self.assertTrue(.4 <= s[0].item() <= 1)
            times.append(s[0].item())
            # 干净输入全为零。每个样本独立加噪，两次前向复用噪声。
            self.assertEqual(xt.unique(dim=0).size(0), len(t))
            torch.testing.assert_close(xt / (1-t), xs / (1-s))
        self.assertGreater(len(set(times)), 1)

    def test_manifold_and_pde(self):
        x = torch.zeros(19, 7)
        with patch.object(self.base, 'encode', wraps=self.base.encode) as encode:
            phase1.train(x, self.base, n_epochs=1, batch_size=8)
            self.assertEqual([len(c.args[1]) for c in encode.call_args_list], [8, 8, 3])
            self.assertTrue(all(c.args[1].unique().numel() > 1 for c in encode.call_args_list))
            encode.reset_mock()
            phase2.train(x, self.model, n_epochs=1, batch_size=8, t_speciation=.4)
            self.check_batches(encode.call_args_list, [8, 8, 3])

    def test_timeseries(self):
        x = torch.zeros(8, 7)
        with patch.object(self.base, 'encode', wraps=self.base.encode) as encode:
            losses(self.base, x, None)
            self.assertGreater(encode.call_args.args[1].unique().numel(), 1)
            encode.reset_mock()
            for _ in range(3):
                losses(self.model, x, .4)
            self.check_batches(encode.call_args_list, [8, 8, 8])

    def test_information_cap_and_js(self):
        # 仅按时间换专家时，共享时间内没有区分样本，且 JS 惩罚不一致。
        a, b = torch.eye(2).repeat_interleave(8, dim=0).chunk(2)
        balance, js = phase2.routing_terms(a, b)
        self.assertEqual(balance.item(), 0.)
        self.assertAlmostEqual(js.item(), math.log(2), places=6)
        # 可区分四位专家，但奖励饱和在 1 比特。
        q = torch.eye(4)
        balance, js = phase2.routing_terms(q, q)
        self.assertAlmostEqual(balance.item(), -math.log(2), places=6)
        self.assertEqual(js.item(), 0.)
        p, q = (x.softmax(-1).requires_grad_() for x in (a, b))
        _, js = phase2.routing_terms(p, q)
        js.backward()
        self.assertTrue(p.grad.abs().sum() > 0 and q.grad.abs().sum() > 0)

    def test_optimizer_and_schedule(self):
        opt = phase2.optimizer(self.model)
        for step, ratio in [(0, 1.), (99, 1.), (100, .5125), (200, .025)]:
            phase2.schedule(opt, step, 200)
            for group, base in zip(opt.param_groups, [.001, .0005]):
                self.assertAlmostEqual(group['lr'].item(), base*ratio, places=9)

    def test_packed_update_and_frozen_decoder(self):
        # 用 CPU 比对 GPU 训练用的矩阵实现与原逐专家网络。
        m = self.model
        m.autoencoder = TemporalNet(2).requires_grad_(False)
        packed = PackedExperts(m.moe.experts)
        decode = m.autoencoder.folded_decode()
        x = torch.randn(8, 48)
        torch.manual_seed(8)
        loss, expected = phase2.losses(m, x, .4)
        loss.backward()
        torch.manual_seed(8)
        fast, actual = phase2.losses(m, x, .4, packed=packed, decode=decode)
        fast.backward()
        torch.testing.assert_close(actual, expected)
        for group, weight in zip(packed.layers, packed.weights):
            grads = torch.stack([l.weight.grad for l in group])
            torch.testing.assert_close(weight.grad.transpose(1, 2), grads, atol=2e-5, rtol=2e-5)
        torch.optim.SGD(packed.parameters(), lr=.01).step()
        packed.export()
        h = torch.randn(8, 64)
        torch.testing.assert_close(packed(h), m.moe.expert_outputs(h)[0])
