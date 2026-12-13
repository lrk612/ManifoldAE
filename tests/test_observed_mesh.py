"""Synthetic checks for observation-only 2D triangulation and gate clipping."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ATLAS = Path(__file__).resolve().parents[1] / 'experiments/atlas'
with patch.object(sys, 'path', [str(ATLAS), *sys.path]):
    from disk import check
    from observed_mesh import inspect, _touches
    from topology import _mesh as native_mesh


def plane():
    # Jitter removes ambiguous Delaunay diagonals of square cells.
    t = torch.arange(-6, 7, dtype=torch.double)
    x = torch.cartesian_prod(t, t)
    return x + .06*torch.randn(x.shape, generator=torch.Generator().manual_seed(7))


def model(code=lambda h: h):
    # Chart 0 owns a central square. The other four touch the sample boundary.
    def gate(h):
        return torch.cat((0*h[:, :1], h-2.4, -h-2.4), 1)
    return SimpleNamespace(
        autoencoder=SimpleNamespace(encode=lambda x, t: x/t),
        moe=SimpleNamespace(gate=gate, experts=[SimpleNamespace(encoder=code)]*5))


class ObservedMesh(unittest.TestCase):
    def test_plane_unordered_and_boundary(self):
        x = plane()
        rows = inspect(model(), x, (16, 24))
        self.assertEqual(len(rows), 2*2*5)
        self.assertEqual(rows, inspect(model(), torch.cat((x.flip(0), x[:2])), (16, 24)))
        for r in rows:
            if r['expert'] == 0:
                self.assertEqual(r['status'], 'pl_disk')
                self.assertEqual((r['components'], r['euler'], r['boundaries']), (1, 1, 1))
                self.assertEqual(r['interior'], r['support'])
                self.assertEqual((r['coverage'], r['folds'], r['contacts']), (1, 0, 0))
            else:
                self.assertGreater(r['boundary_edges'], 0)
                self.assertTrue(r['status'].startswith('unresolved'))

    def test_fold_does_not_change_source_mesh(self):
        x = plane()
        rows = inspect(model(lambda h: torch.stack((h[:, 0].abs(), h[:, 1]), 1)), x, (16,))
        for r in rows:
            if r['expert'] == 0:
                self.assertEqual(r['disk'], 1)
                self.assertGreater(r['folds'], 0)
                self.assertEqual(r['status'], 'pl_issue')
                self.assertEqual(r['pl_pass'], 0)

    def test_annulus_without_fold_is_not_a_disk(self):
        net = model()
        net.moe.experts = net.moe.experts[:2]
        def gate(h):
            r2 = h.square().sum(1)
            return torch.stack((torch.minimum(r2-2.25, 12.25-r2), 0*r2), 1)
        net.moe.gate = gate
        r = inspect(net, plane(), (16,))[0]
        self.assertEqual((r['components'], r['euler'], r['boundaries']), (1, 0, 2))
        self.assertEqual((r['folds'], r['disk'], r['status']), (0, 0, 'pl_issue'))

    def test_low_rank_source_and_empty_experts(self):
        t = torch.linspace(-1, 1, 60, dtype=torch.double)
        x = torch.stack((t, t*.01), 1)
        for r in inspect(model(), x, (8,)):
            self.assertEqual(r['low_rank'], r['support'])
            self.assertEqual((r['coverage'], r['pieces'], r['pl_pass']), (0, 0, 0))
            expected = 'unresolved_empty' if r['expert'] else 'unresolved_coverage'
            self.assertEqual(r['status'], expected)

    def test_degenerate_code(self):
        def collapse(h):
            return torch.where(h.abs().amax(1, keepdim=True) < 1.5, 0., h)
        rows = inspect(model(collapse), plane(), (16,))
        self.assertGreater(rows[0]['degenerate'], 0)
        self.assertEqual(rows[0]['pl_pass'], 0)

    def test_sphere_cap_matches_native_locally(self):
        points, _, _, _, faces, *_ = native_mesh('sphere', 12)
        x = torch.from_numpy(points)
        net = model(lambda h: h[:, :2])
        net.moe.experts = net.moe.experts[:2]
        net.moe.gate = lambda h: torch.stack((h[:, 2]-.2, .2-h[:, 2]), 1)
        native = check(faces, net.moe.gate(x).numpy(), points[:, :2], 0, 0.)
        self.assertTrue(native['pl_pass'])
        row = inspect(net, x, (16,))[0]
        self.assertGreater(row['coverage'], .9)
        self.assertEqual(row['folds'], native['folds'])
        # Missing consensus faces can introduce spurious holes on a true cap.
        if row['boundary_edges']:
            self.assertTrue(row['status'].startswith('unresolved'))

    def test_thick_cloud_rejected(self):
        t = torch.tensor([-1., 1.])
        x = torch.cartesian_prod(t, t, t)
        net = model(lambda h: h[:, :2])
        net.moe.gate = lambda h: h[:, :1]*0
        net.moe.experts = net.moe.experts[:1]
        for r in inspect(net, x, (7,)):
            self.assertEqual(r['thick'], len(x))
            self.assertEqual(r['status'], 'unresolved_coverage')

    def test_chart_touches_middle_of_open_edge_only(self):
        edges = np.array([[0, 1], [2, 3]])
        values = np.array([[-1., 2.], [2., -1.], [-2., 1.], [1., -2.]])
        self.assertEqual(_touches(edges, values, values.min(1) >= 0), 1)

    def test_wrong_code_dimension(self):
        with self.assertRaisesRegex(ValueError, '2D code'):
            inspect(model(lambda h: h[:, :1]), plane())


if __name__ == '__main__':
    unittest.main()
