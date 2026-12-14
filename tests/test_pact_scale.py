"""Exact boundary cases for linear key bounds and paired root diagnostics."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from pact_scale import diameter,separation,keys
    import pact_eval


class PactScaleTests(unittest.TestCase):
    def test_sharp_bound_and_near_tie(self):
        q = torch.tensor([[[[.5]],[[0.]]],[[[.49]],[[0.]]]],dtype=torch.double)
        w = q.new_tensor([[1.],[-1.]])
        s = q@w.T+q.new_tensor([-.25,.25])
        r = separation(q,q,s,diameter(w),3.)
        torch.testing.assert_close(r,q.new_tensor([[1.5,1.,1.,1.],[1.47,.98,.98,0.]]))
        # A constant added to every expert at one state cannot change the result.
        torch.testing.assert_close(r,separation(q,q,s+q*2,diameter(w),3.))

    def test_bound_uses_all_cross_pairs(self):
        q = torch.tensor([[[[0.],[.25]],[[.5],[.75]]]],dtype=torch.double)
        w = q.new_tensor([[1.],[-1.]])
        v = separation(q,q,q@w.T,diameter(w),2.)
        self.assertEqual(v.tolist(),[[.5,.5,.5,0.]])
        with self.assertRaises(ArithmeticError):
            separation(q,q,q@w.T,.5,1.)

    def test_keys_include_chart_but_not_orientation(self):
        p = torch.tensor([[2,1],[1,2],[1,2],[1,3]])
        self.assertEqual(keys(p,torch.tensor([0,0,1,1]),4).tolist(),[6,6,22,23])

    def test_lost_root_needs_both_ends_covered_and_no_common_member(self):
        # Four fixed roots. One remains in the old chart, two have replacements,
        # but one of the two replacements uses the same chart at both ends.
        s = torch.tensor([[1.,0.],[1.,0.],[1.,0.],[0.,1.],
                          [0.,1.],[0.,1.],[1.,0.],[0.,1.]])
        e = torch.zeros_like(s)
        e[-1,1] = .051
        with patch.object(pact_eval,'membership',return_value=(s,e)):
            self.assertEqual(pact_eval.removed(None,(s,torch.zeros(4,dtype=torch.long)),1.),(3,2,1))
