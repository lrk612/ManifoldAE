"""Hand-computable switch diagnostics in the same units as pde_transfer."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1] / 'experiments/atlas'
with patch.object(sys, 'path', [str(ATLAS), *sys.path]):
    from seam_residual import residuals


class SeamResidualTests(unittest.TestCase):
    def test_adjacent_switches_ignore_unselected_experts(self):
        x = torch.arange(4, dtype=torch.double)[:, None]
        y = x[:, None] + torch.tensor([[9., 0., 9.], [.01, .03, 9.],
                                        [.02, .04, .06], [.01, 9., .01]])[..., None]
        rows = residuals(torch.tensor([1, 1, 0, 2]), x, y, 2.)
        self.assertEqual([(r['frame'],r['from_k'],r['to_k']) for r in rows], [(1,1,0),(2,0,2)])
        for r,i,j,k in zip(rows,(1,2),(1,0),(0,2)):
            diff = (y[i:i+2,[j,k]] - x[i:i+2,None])*2.
            self.assertAlmostEqual(r['total_sq'], float(diff.square().mean()))
            self.assertAlmostEqual(r['total_sq'], r['common_sq']+r['half_sq'])
            self.assertAlmostEqual(r['worst_error'], float(diff.abs().max()))
        self.assertAlmostEqual(rows[0]['common_max'], .06)
        self.assertAlmostEqual(rows[0]['half_max'], .02)
        self.assertAlmostEqual(rows[1]['gap_max'], .08)
        self.assertEqual(rows[0]['common_fail'], 1)
        self.assertEqual(rows[0]['convex_fail'], 0)

    def test_common_error_with_identical_predictions(self):
        x = torch.zeros(2, 2, dtype=torch.double)
        y = torch.tensor([[[0., .1]]*2, [[0., 0.]]*2], dtype=x.dtype)
        r, = residuals(torch.tensor([0, 1]), x, y, 1.)
        self.assertEqual((r['both_ok'],r['common_fail'],r['convex_fail']), (0,1,1))
        self.assertEqual(r['half_sq'], 0.)
        self.assertAlmostEqual(r['convex_max'], .1/2**.5)

    def test_convex_oracle_per_frame_and_segment_endpoints(self):
        x = torch.zeros(2, 2, dtype=torch.double)
        labels = torch.tensor([0, 1])
        y = torch.tensor([[[-.1, .02], [.3, .02]], [[.3, .02], [-.1, .02]]], dtype=x.dtype)
        r, = residuals(labels, x, y, 1.)
        self.assertAlmostEqual(r['convex_max'], .02/2**.5)
        self.assertEqual((r['both_ok'],r['common_fail'],r['convex_fail']), (0,1,0))
        y[1,1,0] = .1
        r, = residuals(labels, x, y, 1.)
        self.assertAlmostEqual(r['convex_max'], ((.1**2+.02**2)/2)**.5)
        self.assertEqual(r['convex_fail'], 1)

    def test_threshold_and_opposite_errors(self):
        x = torch.zeros(2, 1, dtype=torch.double)
        labels = torch.tensor([1, 0])
        y = torch.tensor([[[-.05], [.05]]]*2, dtype=x.dtype)
        r, = residuals(labels, x, y, 1.)
        self.assertEqual((r['both_ok'],r['common_fail'],r['convex_fail']), (1,0,0))
        r, = residuals(labels, x, y, 2.)
        self.assertEqual((r['both_ok'],r['common_fail'],r['convex_fail']), (0,0,0))
        self.assertEqual(r['convex_max'], 0.)

    def test_no_switch_or_invalid_input(self):
        x = torch.zeros(2, 1)
        y = torch.zeros(2, 2, 1)
        self.assertEqual(residuals(torch.tensor([1, 1]), x, y, 1.), [])
        with self.assertRaises(ValueError):
            residuals(torch.tensor([-1, 0]), x, y, 1.)
        y[1,0] = torch.nan
        with self.assertRaises(ValueError):
            residuals(torch.tensor([0, 1]), x, y, 1.)


if __name__ == '__main__':
    unittest.main()
