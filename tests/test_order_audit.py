"""The order for scalar chart checks comes from the observations."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from order_audit import ordered


class OrderTests(unittest.TestCase):
    def test_ties_strict_gap_and_runs(self):
        g = torch.tensor([[1.,0.],[1.,1.],[0.,.5],[.25,0.],[1.,0.]])
        z = torch.tensor([[0.,1.],[1.,2.],[4.,4.],[1.,1.],[2.,3.]])
        r = ordered(g,z,torch.tensor([1.,4.,1.,1.]))
        self.assertEqual(r['A_active'],2)
        self.assertEqual(r['A_components'],2)
        self.assertEqual(r['A_overlaps'],1)  # The two intervals touch at 1.
        self.assertEqual(r['A_min_slope'],.5)
        self.assertEqual(r['A_reversals'],0)
        self.assertEqual(r['U_components'],2)
        self.assertEqual(r['U_reversals'],1)

    def test_wrap_and_distance(self):
        g = torch.tensor([[1,0],[1,0],[0,1],[0,1],[1,0]])
        z = torch.tensor([[1,0],[2,0],[9,0],[7,1],[0,0]])
        d = torch.tensor([1.,1.,1.,1.,10.])
        ref = ordered(g,z,d,closed=True)
        self.assertEqual(ref['A_components'],1)
        self.assertEqual(ref['A_min_slope'],.1)
        self.assertEqual(ref['U_reversals'],0)
        for k in range(5):
            self.assertEqual(ref,ordered(g.roll(k,0),z.roll(k,0),d.roll(k),True))

    def test_whole_circle_and_plateau(self):
        z = torch.tensor([[0.],[1.],[1.],[.5]],dtype=torch.double)
        r = ordered(z,z,torch.ones(4),True)
        self.assertEqual(r['A_reversals'],2)
        self.assertEqual(r['A_flat'],1)
        self.assertEqual(r['A_min_slope'],0.)
        r = ordered(z,z,torch.ones(3))
        self.assertEqual(r['A_reversals'],1)

    def test_singletons_inactive_experts_and_invalid_lengths(self):
        g = torch.eye(4)[:3]
        z = torch.zeros_like(g)
        r = ordered(g,z,torch.ones(2))
        self.assertEqual(r['A_active'],3)
        self.assertIsNone(r['A_min_slope'])
        self.assertEqual(r['U_overlaps'],0)
        for d in [torch.ones(3),torch.zeros(2),torch.tensor([1.,float('nan')])]:
            with self.assertRaises(ValueError):
                ordered(g,z,d)
