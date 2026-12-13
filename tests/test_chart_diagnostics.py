"""检查分支报告的对照口径、临时门控损失与归档输入。"""
import csv
import math
from pathlib import Path
from statistics import median
import tempfile
import unittest

import numpy as np
import torch

from core.model import MoE_BottleneckNet
from timeseries.series import Series
from timeseries.train import losses


RESULTS = Path(__file__).resolve().parents[1] / 'experiments/charts/results'


def table(name):
    with (RESULTS / name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


class ChartTests(unittest.TestCase):
    def test_gate_penalty(self):
        torch.manual_seed(1)
        model = MoE_BottleneckNet(7, intrinsic_dim=4, n_experts=8)
        model.autoencoder.requires_grad_(False)
        x = torch.randn(32, 7)
        torch.manual_seed(2)
        ordinary, _ = losses(model, x, .3)
        torch.manual_seed(2)
        warm, parts = losses(model, x, .3, torch.tensor(.5))
        main, balance, _ = parts
        expected = .5 * main * (1 + balance / math.log(8))
        torch.testing.assert_close(warm, ordinary + expected)
        # 门控附加项不通过主损失改变专家的梯度。
        expert = next(model.moe.experts.parameters())
        torch.testing.assert_close(torch.autograd.grad(warm, expert)[0],
                                   torch.autograd.grad(ordinary, expert)[0])
        torch.manual_seed(2)
        inactive, _ = losses(model, x, .3, torch.tensor(0.))
        self.assertTrue(torch.equal(inactive, ordinary))

    def test_prepared_windows(self):
        # 同一原始数组，带节点标签和只含 x 两种格式应等价。
        x = np.arange(600, dtype='f').reshape(300, 2, 1)
        with tempfile.TemporaryDirectory() as root:
            np.savez(Path(root) / 'solar.npz', x=x, nodes=[1, 2])
            np.savez(Path(root) / 'unnamed.npz', x=x)
            a = Series('solar', 'cpu', root)
            b = Series('unnamed', 'cpu', root, window=24)
        for split in ('train', 'val', 'test'):
            torch.testing.assert_close(a.get(getattr(a, split)), b.get(getattr(b, split)))

    def test_temporal_results(self):
        rows = table('timeseries.csv')
        self.assertEqual(len({r['数据集'] for r in rows}), 29)
        for retained, size, expected in [(True, 11, 13.06), (False, 18, .34)]:
            group = [r for r in rows if (float(r['最大专家占比 (%)']) < 90) == retained]
            self.assertEqual(len(group), size)
            gains = [100*(1-float(r['Top1 当前值 NRMSE'])/float(r['K1 当前值 NRMSE'])) for r in group]
            self.assertEqual(round(median(gains), 2), expected)
        paired = table('paired.csv')
        self.assertEqual(len({(r['dataset'], r['mode'], r['seed']) for r in paired}), 36)
        route = table('route.csv')
        self.assertEqual(len(route), 9)
        for dataset, wins in [('etth1', 3), ('etth2', 1), ('ettm2', 0)]:
            count = sum(float(r['hard']) < float(r['fixed']) for r in route if r['dataset'] == dataset)
            self.assertEqual(count, wins)

    def test_circle_controls(self):
        self.assertEqual(len(table('all_metrics.csv')), 19)
        arcs = table('arcs.csv')
        self.assertEqual(len(arcs), 6)
        for seed in '123':
            pair = [r for r in arcs if r['seed'] == seed]
            self.assertEqual({r['expert'] for r in pair}, {'0', '1'})
            self.assertAlmostEqual(sum(float(r['share']) for r in pair), 1.)
        self.assertEqual(len(table('sine_metrics.csv')), 8)
        slices = [r for r in table('regions.csv') if r['name'] == 'closed' and r['K'] == '2']
        self.assertEqual(len(slices), 6)
        self.assertTrue(all(r['monotone'] == 'True' for r in slices))
