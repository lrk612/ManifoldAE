"""Regression checks for fixed-frame membership comparisons."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from pact_members import compare,membership


class PactMemberTests(unittest.TestCase):
    def test_different_experts_and_decoders_on_same_frames(self):
        def model(bias):
            base = SimpleNamespace(encode=lambda u,t:u/t,decode=lambda z:z+bias)
            moe = SimpleNamespace(gate=lambda h:h,experts=[lambda h:(h,None),lambda h:(h+1,None)])
            return SimpleNamespace(autoencoder=base,moe=moe)
        x = torch.arange(1026,dtype=torch.double).reshape(-1,2).requires_grad_()
        s,e = membership(model(0.),x,.1)
        self.assertFalse(s.requires_grad or e.requires_grad)
        torch.testing.assert_close(s,x)
        torch.testing.assert_close(e,e.new_tensor([0.,.1*2**.5]).expand_as(e))
        b = membership(model(-1.),x,.1)
        torch.testing.assert_close(b[1],e.flip(1))
        out = compare((s,e),b)
        self.assertEqual(out['member_raw_lost'],0)
        self.assertEqual(out['member_gained_frames'],513)

    def test_fixed_denominator_survives_equal_total_coverage(self):
        # Exchange owners, lose both members, regain a frame, retain one and add another.
        s = torch.tensor([[0.,-.5,-1.],[0.,0.,-1.],[-1.,0.,-1.],[-1.,-1.,0.]])
        t = torch.tensor([[-1.,0.,-1.],[-1.,0.,0.],[-1.,0.,-1.],[-1.,0.,0.]])
        e,f = torch.full_like(s,.05),torch.full_like(t,.05)
        e[2] = .051
        f[1] = .051
        expected = dict(n=4,K=3,raw_before=5,raw_after=6,raw_lost=2,raw_gained=3,
                        good_before=4,good_after=4,kept=1,ejected=2,degraded=1,gained=3,
                        covered_before=3,covered_after=3,lost_frames=1,gained_frames=1,
                        swapped_frames=1)
        self.assertEqual(compare((s,e),(t,f)),{'member_'+k:v for k,v in expected.items()})

    def test_reject_broadcasting_and_invalid_errors(self):
        a = torch.zeros(2,3)
        for item in ((a[:1],a[:1]),(a,a[:,:1]),(a,a-1),(a+torch.nan,a),(a,a+torch.inf)):
            with self.assertRaises(ValueError):
                compare((a,a),item)
        for unit in (0.,float('nan')):
            with self.assertRaises(ValueError):
                membership(None,a,unit)


if __name__=='__main__':
    unittest.main()
