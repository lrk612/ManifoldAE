"""Analytic Soft Jacobians with and without a routing-induced collapse."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from soft_tangent import audit_soft,tangent_terms


class LinearBranches:
    """Each branch translates x by a constant. Only the gate changes slope."""
    def __init__(self,constant=False):
        self.constant = constant
        self.sizes = []
        self.autoencoder = SimpleNamespace(encode=lambda x,t:x/t,decode=lambda f:f)
        self.moe = self

    def expert_outputs(self,h):
        self.sizes.append(len(h))
        q = h[:,:1]
        score = q*0+2 if self.constant else 256*q
        p = torch.cat((score,torch.zeros_like(q)),1).softmax(1)
        e = torch.zeros_like(h)
        e[:,0] = 1/128
        return torch.stack((h-e,h+e),1),p


class SoftTangentTests(unittest.TestCase):
    def test_routing_cancels_identity_at_switch(self):
        net = LinearBranches()
        x = torch.arange(-64,65,dtype=torch.double)[:,None]/64
        row = audit_soft(net,x,3.,False)
        self.assertEqual(net.sizes,[64,64,1])
        self.assertEqual(row['overlap_n'],1)
        self.assertEqual(row['soft_bad'],1)
        self.assertEqual(row['overlap_bad'],1)
        self.assertAlmostEqual(row['soft_dmax'],1.)
        self.assertAlmostEqual(row['routing_max'],1.)
        self.assertAlmostEqual(row['overlap_dmax'],1.)
        self.assertLess(row['branch_max'],1.e-12)
        self.assertLess(row['product_max'],1.e-12)

    def test_closed_loop_and_empty_overlap(self):
        t = torch.arange(12,dtype=torch.double)*(torch.pi/6)
        x = torch.stack((t.sin(),t.cos()),1)
        row = audit_soft(LinearBranches(True),x,1.,True)
        self.assertEqual(row['overlap_n'],0)
        self.assertIsNone(row['overlap_dp95'])
        self.assertIsNone(row['overlap_bad'])
        self.assertEqual(row['soft_bad'],0)
        self.assertLess(row['soft_dmax'],1.e-12)
        self.assertEqual(row['routing_p95'],0.)

    def test_worst_direction_independent_of_basis(self):
        x = torch.zeros(3,2,dtype=torch.double)
        basis = x.new_tensor([[.6,.8],[-.8,.6]]).expand(3,-1,-1)
        total,routing,branch,residual,overlap = tangent_terms(LinearBranches(),x,basis)
        torch.testing.assert_close(total,torch.ones_like(total))
        torch.testing.assert_close(routing,total)
        self.assertTrue(overlap.all())
        self.assertLess(float(branch.max()+residual.max()),1.e-12)

    def test_undefined_direction_is_not_a_pass(self):
        with self.assertRaises(ValueError):
            audit_soft(LinearBranches(),torch.ones(3,2,dtype=torch.double),1.,False)


if __name__=='__main__':
    unittest.main()
