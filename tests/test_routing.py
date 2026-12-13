"""在 CPU 上核对固定加噪与真实采样的专家编号。"""

import unittest
from pathlib import Path

import numpy as np
import torch

from core.model import MoE_BottleneckNet
from core.routing import consistency, fixed_routes
from core.run import phase2_paths
from pde.evaluate import sample


class RoutingTests(unittest.TestCase):
    def test_isolated_checkpoints(self):
        seed = Path('seed1')
        for stage in ('all', 'phase2', 'test'):
            self.assertEqual(phase2_paths(seed, stage), (seed / 'merged', seed / 'merged'))
        self.assertEqual(phase2_paths(seed, 'test-master'), (seed, seed / 'master_eval'))

    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1)
        self.model = MoE_BottleneckNet(6, intrinsic_dim=1, n_experts=2).eval()

    def test_consistency_counts_returns(self):
        # 第二条路径最终回到原专家，仍有两次切换。
        z = np.array([[0, 0, 0, 1], [0, 1, 1, 1], [0, 0, 1, 1]])
        self.assertEqual(consistency(z), (.5, .75))

    @torch.no_grad()
    def test_fixed_grid(self):
        x = torch.randn(203, 6)
        state = torch.get_rng_state()
        routes = fixed_routes(self.model, x, .4)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(routes.shape, (33, 192 * 64))
        eps = torch.randn(64, 6, generator=torch.Generator().manual_seed(20261213))
        pts = x[torch.linspace(0, len(x) - 1, 192).long()]
        for step in (0, 8, 32):
            t = min(.99, .4 + (step + .5) * .6 / 33)
            xt = (t * pts[:, None] + (1 - t) * eps[None]).reshape(-1, 6)
            h = self.model.autoencoder.encode(xt, xt.new_full((len(xt), 1), t))
            expected = self.model.moe.gate(h).softmax(-1).argmax(-1)
            np.testing.assert_array_equal(routes[step], expected.numpy())

    def test_small_reference_and_field_chunks(self):
        x = torch.randn(5, 6)
        full = fixed_routes(self.model, x, .98)
        self.assertEqual(full.shape, (33, 5 * 64))
        self.model.autoencoder.field_shape = (1, 2, 3)
        np.testing.assert_array_equal(full, fixed_routes(self.model, x, .98))

    def test_record_only_active_euler_steps(self):
        noise = torch.randn(7, 6)
        for hard in (False, True):
            # 用独立钩子核对两种采样方式实际访问的专家。
            expected = []
            hook = self.model.register_forward_hook(
                lambda _, inputs, out: expected.append(out[1].squeeze(-1).argmax(-1)))
            reference = sample(self.model, noise, .4, hard)
            hook.remove()
            routes = []
            actual = sample(self.model, noise, .4, hard, routes=routes)
            self.assertEqual(len(routes), int((torch.linspace(.01, .99, 100) >= .4).sum()))
            torch.testing.assert_close(routes, expected)
            torch.testing.assert_close(actual, reference, atol=0, rtol=0)
            self.assertEqual(consistency(routes), consistency(torch.stack(expected).numpy()))


if __name__ == '__main__':
    unittest.main()
