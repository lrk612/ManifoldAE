"""Training pairs and stratified controls for the rank experiment."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from rank_bank import closest_w,draws,minimum,receivers,stratify
    from rank_select import select


class RankBankTests(unittest.TestCase):
    def test_receiver_excludes_owner_and_uses_separate_worst_states(self):
        scores = torch.tensor([[[4.,3.,2.],[5.,2.,3.],[3.,3.,1.]]])
        errors = torch.tensor([[[0.,.05,.01],[0.,.00,.08],[0.,.00,.02]]])
        # Expert 1 costs 3+1, expert 2 costs 2+1.6.
        k,ok,j,cost,gap,err = receivers(scores,errors)
        self.assertEqual((k.item(),ok.item(),j.item()),(0,True,2))
        torch.testing.assert_close(torch.stack([cost,gap,err])[:,0],
                                   scores.new_tensor([3.6,2.,.08]))
        scores[0,2,1] = 4.
        self.assertFalse(receivers(scores,errors)[1].item())

    def test_one_opponent_per_departure_with_stable_ties(self):
        pair = torch.tensor([[3,0],[1,0],[3,1],[1,2],[3,2]])
        q = torch.tensor([.3,.2,.1,.4,.1])
        self.assertEqual(minimum(pair,q,5).tolist(),[1,2])

    def test_chord_uses_locations_of_closest_reconstructions(self):
        y = torch.tensor([[[[-3.,0.,0.],[-1.,0.,0.],[1.,0.,0.]],
                           [[0.,-1.,1.],[0.,1.,1.],[0.,3.,1.]]]])
        x = y.clone()
        x[:,1] += y.new_tensor([3.,0.,3.])
        # Closest half-edges are the second piece of A and first piece of B.
        w,q,length = closest_w(x,y)
        torch.testing.assert_close(w,x.new_tensor([[3.,0.,4.]]))
        torch.testing.assert_close(q,x.new_tensor([.2]))
        torch.testing.assert_close(length,x.new_tensor([5.]))
        v,r,span = closest_w(3*x.flip(1)+2,3*y.flip(1)+2)
        torch.testing.assert_close(v,-3*w)
        torch.testing.assert_close(r,q)
        torch.testing.assert_close(span,3*length)

    def test_strata_are_invariant_to_monotone_rescaling_per_expert(self):
        k = torch.arange(36)%2
        cols = [torch.arange(36).float().roll(i) for i in range(5)]
        group = stratify(k,cols)
        changed = [x*(1+k)+100*k for x in cols]
        self.assertTrue(torch.equal(group,stratify(k,changed)))
        self.assertTrue(torch.equal(group//72,k))

    def test_relative_and_absolute_quotas_include_same_strata_in_each_arm(self):
        risk = torch.tensor([.9,.2,.5,.3,.1,.4,.6,.7,.8,.1,.3,.2,.9])
        group = torch.tensor([3,7,7,3,7,7,3,3,3,8,8,8,9])
        state = torch.random.get_rng_state()
        for sample,counts in ((lambda:draws(risk,group,328),[3,7,8]),
                              (lambda:select(risk,group),[3,3,7])):
            arms,repeat = sample(),sample()
            for arm,ix in arms.items():
                self.assertEqual(group[ix].tolist(),counts)
                self.assertEqual(len(ix.unique()),len(ix))
                self.assertTrue(torch.equal(ix,repeat[arm]))
            self.assertFalse(torch.isin(arms['high'],arms['low']).any())
        self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
        self.assertEqual(arms['high'].tolist(),[0,8,2])
        self.assertEqual(arms['low'].tolist(),[3,6,4])

    def test_no_comparable_conflict_or_nonfinite_risk(self):
        for scores in ([.6,.4,.1],[.6,.7,float('nan')]):
            with self.assertRaises(ValueError):
                select(torch.tensor(scores),torch.tensor([0,1,1]))


if __name__=='__main__':
    unittest.main()
