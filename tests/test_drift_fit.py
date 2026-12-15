"""Check split orientation, calibration and parent-domain invariance."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from drift_fit import direction,width
    from handoff_split import MaxRefined,centered


class DriftFit(unittest.TestCase):
    def test_drift_penalizes_a_constant_reconstruction_bias(self):
        step = torch.eye(2,dtype=torch.double)
        h = torch.cat([step,-step])
        roots = h.new_tensor([[[1.,.5],[-1.,-.5]]])
        residual = h.new_tensor([2.,0.]).expand_as(h)
        a,m = direction(h,roots,step,residual,0)
        torch.testing.assert_close(a,centered(h,roots,step))
        self.assertEqual(m,0.)
        # Isotropic denominator, one chord (2,1). Penalize only its first axis.
        b,w = direction(h,roots,step,residual,16)
        self.assertGreater(w,0.)
        self.assertAlmostEqual(float((a[0]/a[1]).abs()),2.)
        self.assertAlmostEqual(float((b[0]/b[1]).abs()),2./(1+16*1.25))

    def test_width_uses_both_labels_and_excludes_parent_exits(self):
        d = torch.tensor([[0.,0.],[.25,.25],[0.,.5]],dtype=torch.double)
        p = d.new_tensor([[.5,0.],[0.,.75],[100.,0.]])
        gain,n,q = width(d,p)
        self.assertEqual(n,2)
        self.assertAlmostEqual(q,2.9)
        self.assertAlmostEqual(gain,.9/2.9)
        self.assertEqual(width(d,p*0), (1.,2,0.))
        for s in (slice(2,None),slice(0,0)):
            self.assertEqual(width(d[s],p[s]),(1.,0,0.))

    def test_gain_rescales_signed_gaps_without_moving_ties_or_parent_logits(self):
        h = torch.tensor([[0.,-2.],[1.,-1.],[2.,0.]])
        charts = torch.tensor([1,0])
        gate = MaxRefined(torch.nn.Identity(),charts,torch.eye(2),torch.tensor([-1.,1.]))
        raw = gate(h)
        gate.register_buffer('gain',torch.tensor([.25,.5]))
        wide = gate(h)
        torch.testing.assert_close(torch.maximum(wide[:,charts],wide[:,2:]),h[:,charts])
        gap = wide[:,2:]-wide[:,charts]
        torch.testing.assert_close(gap,(raw[:,2:]-raw[:,charts])*gate.gain)
        self.assertTrue(torch.equal(gap.sign(),h.new_tensor([[-1.,-1.],[0.,0.],[1.,1.]])))


if __name__=='__main__':
    unittest.main()
