"""无需下载 PDE 数据或 GPU 的回归测试。"""

import unittest

import numpy as np
import torch

from core import phase1, phase2
from core.model import BottleneckNet, MoE_BottleneckNet, decode_soft
from core.run import check_backbone
from manifolds.datasets import ManifoldDataset
from manifolds.evaluate import wasserstein_distance
from pde.conv_backbone import SpatialMoEBottleneckNet
from pde.evaluate import generation_distance


class GenerationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        torch.set_num_threads(1)

    def test_phase2_freezes_only_backbone(self):
        x = torch.randn(16, 64)
        base = BottleneckNet(64)
        phase1.train(x, base, n_epochs=1)
        model = MoE_BottleneckNet(64, intrinsic_dim=1, n_experts=2)
        model.autoencoder.load_state_dict(base.state_dict())
        before = {k: p.detach().clone() for k, p in model.moe.named_parameters()}
        phase2.train(x, model, n_epochs=1, t_speciation=.4)
        check_backbone(base, model)
        for block in ('gate', 'experts.0', 'experts.1'):
            self.assertTrue(any(not torch.equal(p, before[k])
                                for k, p in model.moe.named_parameters() if k.startswith(block)))

    def test_switch_and_top1(self):
        model = MoE_BottleneckNet(64)
        x = torch.randn(8, 64)
        t = torch.full((len(x), 1), .2)
        prediction, weights = phase2.sampling_prediction(model, x, t, .5)
        self.assertIsNone(weights)
        torch.testing.assert_close(prediction, model.autoencoder(x, t))
        t.fill_(.8)
        soft, gate = phase2.sampling_prediction(model, x, t, .5)
        hard, one_hot = phase2.sampling_prediction(model, x, t, .5, hard=True)
        h = model.autoencoder.encode(x, t)
        outputs, _ = model.moe.expert_outputs(h)
        selected = gate.argmax(-1)
        torch.testing.assert_close(one_hot, torch.nn.functional.one_hot(selected, 4).float())
        torch.testing.assert_close(hard, model.autoencoder.decode(outputs[torch.arange(len(x)), selected]))
        predictions = torch.stack([model.autoencoder.decode(z) for z in outputs.unbind(1)], dim=1)
        torch.testing.assert_close(soft, (predictions * gate[..., None]).sum(1))

    def test_chunked_soft_decodes_before_weighting(self):
        # 分块边界落在样本的三个专家之间，两个相反特征混合前后的平方不同。
        z = torch.tensor([[-1.], [1.], [2.]]).repeat(11000, 1, 1)
        gate = torch.tensor([.25, .25, .5]).repeat(len(z), 1)
        actual = decode_soft(torch.square, z, gate)
        torch.testing.assert_close(actual, torch.full((len(z), 1), 2.5))

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_phase2_graph_including_partial_batch(self):
        # 超过预热 32 步和调度间隔 100 步，覆盖整批和尾批两张图。
        x = torch.randn(71, 21)

        def fit(graph, device):
            torch.manual_seed(1)
            model = MoE_BottleneckNet(21, intrinsic_dim=3, n_experts=6).to(device)
            history = phase2.train(x, model, n_epochs=21, batch_size=16,
                                   t_speciation=.25, cuda_graph=graph)
            return model.state_dict(), history

        for index in range(min(2, torch.cuda.device_count())):
            device = f'cuda:{index}'
            eager, a = fit(False, device)
            captured, b = fit(True, device)
            np.testing.assert_allclose(a, b, rtol=1e-6)
            torch.testing.assert_close(eager, captured)

    def test_native_grids(self):
        for height, width in ((100, 100), (128, 128), (200, 100)):
            model = SpatialMoEBottleneckNet((2, height, width))
            x = torch.randn(2, 2 * height * width)
            t = torch.ones(2, 1)
            output, gate = model(x, t)
            self.assertEqual(output.shape, x.shape)
            h = model.autoencoder.encode(x, t)
            predictions = [model.autoencoder.decode(expert(h)[0]) for expert in model.moe.experts]
            torch.testing.assert_close(output, (gate * torch.stack(predictions, dim=1)).sum(1))

    def test_metric_coordinates_and_masses(self):
        ds = ManifoldDataset('klein', n_steps=63, high_dim=64, noise=0.)
        high, native, _ = ds.get_full_data()
        self.assertEqual(native.shape, (64, 4))
        np.testing.assert_allclose(ds.project_down(high.numpy()), native.numpy(), atol=1e-6)
        # 第四维的偏差不能因为画图时只取前三维而丢失。
        self.assertAlmostEqual(wasserstein_distance(np.zeros((1, 4)), np.eye(4)[-1:]), 1.)
        # 两个参考点各携带 1/2 质量，三个生成点各携带 1/3 质量。
        self.assertAlmostEqual(generation_distance(torch.tensor([[0.], [2.]]),
                                                   torch.tensor([[0.], [0.], [2.]])), 1 / 3)


if __name__ == '__main__':
    unittest.main()
