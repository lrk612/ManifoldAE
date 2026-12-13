"""流形重建留出点、训练尺度和三种推理模式。"""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from core.model import MoE_BottleneckNet
from manifolds.datasets import ManifoldDataset
from manifolds.evaluate import reconstruction_scores
from manifolds.lorenz import LorenzDataset


class ManifoldReconstructionTests(unittest.TestCase):
    def test_held_out_points_preserve_draw_order(self):
        for name in ('circle', 'sphere', 'torus', 'mobius', 'klein'):
            ds = ManifoldDataset(name, n_steps=64, high_dim=64, seed=1, noise=0.)
            control = ManifoldDataset(name, n_steps=64, high_dim=64, seed=1, noise=0.)
            test = ds.reconstruction_points()
            train = ds.get_full_data()[0]
            self.assertTrue(torch.equal(train, control.get_full_data()[0]))
            self.assertEqual(test.shape, (64, 64))
            # Möbius 训练序列的首尾可能重合，只检查新增的测试点。
            all_points = torch.unique(torch.cat((test, train)), dim=0)
            self.assertEqual(len(all_points) - len(torch.unique(train, dim=0)), len(test))

    def test_lorenz_split_and_training_statistics(self):
        def tracks(initial):
            return initial[:, None, :] + .01 * np.arange(2000)[None, :, None]

        with patch('manifolds.lorenz._integrate', side_effect=tracks):
            ds = LorenzDataset()
            test = ds.reconstruction_points()
        rng = np.random.default_rng(20261207)
        all_tracks = tracks(rng.uniform([-16, -16, 12], [16, 16, 40], size=(26, 3)))
        train = all_tracks[:16]
        expected = (all_tracks[16:, ::4] - train.mean((0, 1))) / train.std((0, 1))
        np.testing.assert_allclose(ds.project_down(test.numpy()), expected.reshape(-1, 3), atol=2e-6)

    def test_nrmse_uses_centered_training_scale(self):
        ds = ManifoldDataset('circle', n_steps=32, high_dim=64, seed=1, noise=0.)
        train = ds.get_full_data()[0][:32]
        model = MoE_BottleneckNet(64, intrinsic_dim=1, n_experts=2)
        scores = reconstruction_scores(ds, train, model.autoencoder, model)
        test = ds.reconstruction_points()
        t = test.new_full((len(test), 1), .99)
        for label, net in (('Phase1', model.autoencoder), ('Soft', model), ('Top1', model)):
            y = net(t * test, t) if label == 'Phase1' else net(t * test, t, hard=label == 'Top1')[0]
            expected = (y - test).double().norm() / (train - train.mean(0)).double().norm()
            self.assertAlmostEqual(scores[label], expected.item(), places=6)
