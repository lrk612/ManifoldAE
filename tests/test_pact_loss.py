"""Unordered routing, detached reconstruction tests and whole-edge coverage."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from pact_fit import pairs
    from pact_loss import exclusion,protect


class PactLossTests(unittest.TestCase):
    def candidate(self):
        # Only expert 0 is shared. On side A, expert 1 fails at the midpoint.
        s = torch.tensor([[[[3.,2.,1.],[3.,2.,.5],[3.,2.,1.]],[[3.,2.,.4]]*3]],
                         dtype=torch.double)
        e = torch.zeros_like(s)
        e[0,0,1,1] = .051
        e[0,0,:,2] = .05
        e[0,1,:,1:] = .06
        return s,e

    def test_one_challenger_must_cover_entire_edge(self):
        s,e = self.candidate()
        loss = exclusion(s.requires_grad_(),e.requires_grad_())
        self.assertAlmostEqual(float(loss),.55+2.5)
        loss.backward()
        expected = torch.zeros_like(s)
        expected[0,0,1] = s.new_tensor([1.,0.,-1.])
        torch.testing.assert_close(s.grad,expected)
        self.assertIsNone(e.grad)

    def test_easier_side_wins_and_permutations_preserve_gradients(self):
        s,e = self.candidate()
        e[0,1,:,1] = .05
        s[0,1,2,1] = 1.75
        loss = exclusion(s.requires_grad_(),e)
        self.assertAlmostEqual(float(loss),.55+1.25)
        loss.backward()
        expected = torch.zeros_like(s)
        expected[0,1,2] = s.new_tensor([1.,-1.,0.])
        torch.testing.assert_close(s.grad,expected)
        def permute(x):
            return x.flip((1,2))[...,[2,0,1]]
        z = permute(s.detach()).requires_grad_()
        offset = torch.arange(6,dtype=z.dtype).reshape(1,2,3,1)
        other = exclusion(z+offset,permute(e))
        torch.testing.assert_close(other,loss)
        other.backward()
        torch.testing.assert_close(z.grad,permute(s.grad))

    def test_impossible_rows_and_self_nomination_have_zero_gradient(self):
        s,e = self.candidate()
        e[0,0,0,2] = .051  # Only 0 itself qualifies over either entire edge.
        z = s.repeat(2,1,1,1).requires_grad_()
        loss = exclusion(z,torch.cat([e,torch.ones_like(e)]))
        self.assertEqual(float(loss),0.)
        loss.backward()
        torch.testing.assert_close(z.grad,torch.zeros_like(z))

    def test_third_expert_may_be_shared_at_different_positions(self):
        s = torch.tensor([[[[1.,0.,0.]]*3,[[0.,1.,0.]]*3]],dtype=torch.double)
        s[0,0,2,2] = .6
        s[0,1,0,2] = .7
        e = torch.zeros_like(s)
        self.assertAlmostEqual(float(exclusion(s,e)),.55-.4)
        s[0,0,2,2] = .5
        self.assertEqual(float(exclusion(s,e)),0.)

    def test_protect_ignores_all_bad_and_all_good_rows(self):
        s = torch.tensor([[1.,2.,3.]]*3,dtype=torch.double,requires_grad=True)
        e = torch.tensor([[.06]*3,[.05]*3,[.01,.05,.051]],requires_grad=True)
        loss = protect(s,e)
        self.assertAlmostEqual(float(loss),1.55/3)
        loss.backward()
        expected = torch.zeros_like(s)
        expected[-1] = s.new_tensor([0.,-1.,1.])/3
        torch.testing.assert_close(s.grad,expected)
        self.assertIsNone(e.grad)


class PactPairsTests(unittest.TestCase):
    def test_fine_probe_finds_shared_nonwinner_missed_by_three_points(self):
        s = torch.tensor([[[1.,0.,0.]]*9,[[0.,1.,0.]]*9])
        s[0,1,2] = .6
        s[1,7,2] = .8
        e = torch.full_like(s,.05)
        ij = torch.tensor([[0,1]])
        coarse = pairs(s[:,::4],e[:,::4],ij)
        self.assertEqual(coarse,dict(n=1,covered=1,different=1,still_shared=0,apart=1,passed=1))
        fine = pairs(s,e,ij)
        self.assertEqual(fine,dict(n=1,covered=1,different=1,still_shared=1,apart=0,passed=0))
        self.assertEqual(fine,pairs(s,e,ij.flip(1)))

    def test_coverage_requires_one_good_member_along_each_whole_side(self):
        s = torch.tensor([[[1.,.8,0.]]*3,[[0.,0.,1.]]*3])
        e = torch.zeros_like(s)
        e[0,0,0] = .06
        e[0,2,1] = .06  # Each point has a good member, but no single expert spans side A.
        ij = torch.tensor([[0,1]])
        self.assertEqual(pairs(s,e,ij),dict(n=1,covered=0,different=1,still_shared=0,apart=1,passed=0))
        e[0,2,1] = .05
        self.assertEqual(pairs(s,e,ij)['passed'],1)
        s[0,1,1] = .5  # The good expert lies on the excluded margin at one point.
        self.assertEqual(pairs(s,e,ij)['covered'],0)

    def test_top_comparison_uses_all_pairs_of_positions(self):
        s = torch.tensor([[[1.,0.,0.],[1.,0.,0.],[0.,0.,1.]],
                          [[0.,0.,1.],[0.,1.,0.],[0.,1.,0.]]])
        result = pairs(s,torch.zeros_like(s),torch.tensor([[0,1]]))
        self.assertEqual(result,dict(n=1,covered=0,different=0,still_shared=0,apart=0,passed=0))


if __name__=='__main__':
    unittest.main()
