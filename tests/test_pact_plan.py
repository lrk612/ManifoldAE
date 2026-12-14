"""Small deterministic arc plans with known feasible directions and shared vertices."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from pact_plan import greedy,options,plans


class PactPlanTests(unittest.TestCase):
    def test_contrast_and_cost_depend_on_worst_of_three_relative_scores(self):
        s = torch.tensor([[[[0.,-.1,-2.],[0.,-.4,-2.],[0.,-.3,-2.]],
                           [[0.,-2.,-.8],[0.,-1.6,-.5],[0.,-2.,-.7]]]])
        e = torch.zeros_like(s)
        e[0,0,1,1] = .05
        k = torch.tensor([0])
        cost,c = options(s,e,k)
        self.assertTrue(cost[:,:,0].isinf().all())
        torch.testing.assert_close(c[0,:,1:],torch.tensor([[1.2,-1.5],[-1.9,1.2]]))
        torch.testing.assert_close(cost[0,:,1:],torch.tensor([[1.4,4.6],[5.,.8]]))
        # Per-point offsets leave relative scores unchanged. Swapping sides reverses options.
        t = s.flip(1)+torch.arange(6).reshape(1,2,3,1)
        other,d = options(t,e.flip(1),k)
        torch.testing.assert_close(other,cost.flip(1))
        torch.testing.assert_close(d,c.flip(1))

    def test_eligibility_requires_receiver_and_opposite_owner(self):
        s = torch.zeros(1,2,3,3)
        s[...,2] = 1.
        e = torch.full_like(s,.05)
        e[0,0,1,0] = .051
        cost,_ = options(s,e,torch.tensor([2]))
        self.assertEqual(cost.isfinite().tolist(),[[[False,True,False],[True,True,False]]])
        e[0,1,2,2] = .051
        cost,_ = options(s,e,torch.tensor([2]))
        self.assertEqual(cost.isfinite().tolist(),[[[False]*3,[True,True,False]]])
        s[0,0,2,0] = 2.
        with self.assertRaises(ValueError):
            options(s,e,torch.tensor([2]))

    def test_greedy_retries_alternative_expert_or_side_and_rejects_conflicts(self):
        vertices = torch.tensor([[3,20],[2,30],[19,40],[21,60],[70,89]])
        cost = torch.full((5,2,3),torch.inf)
        cost[0,0,1] = 0.  # Bind 3,4 to 1 and 20,21 to 0.
        cost[1,0,2] = 1.  # Its right endpoint 3 already needs expert 1.
        cost[1,0,1] = 2.
        cost[2,0,1] = 3.  # Vertex 20 must stay at 0. Move edge 40 instead.
        cost[2,1,1] = 4.
        cost[3,0,1] = 5.  # Vertex 21 cannot move either.
        choice = greedy(vertices,torch.zeros(5,dtype=torch.long),cost)
        self.assertEqual(choice.tolist(),[1,1,4,-1,-1])
        with self.assertRaises(ValueError):
            greedy(torch.tensor([[4,5]]),torch.tensor([0]),cost[:1])
        with self.assertRaises(ValueError):
            greedy(vertices[:1],torch.tensor([1]),cost[:1])

    def test_matched_keeps_same_pairs_but_only_consistent_removes_conflict(self):
        # Real vertex IDs, not dense edge indices, determine endpoint conflicts.
        ids = torch.tensor([10,30,29,50,31,60,72,100,120,130])
        s = torch.zeros(10,3,2,dtype=torch.double)
        s[:,:,1] = -s.new_tensor([.05,3.,.1,2.,.2,3.,1.,2.,1.2,.2])[:,None]
        e = torch.zeros_like(s)
        e[5,:,1] = .1  # No alternative side for the edge sharing vertex 31.
        e[6:8,:,1] = .1  # Neither direction of the fourth pair is eligible.
        bank = dict(pair=torch.arange(10).view(5,2),k=torch.zeros(5,dtype=torch.long),
                    j=torch.ones(5,dtype=torch.long))
        ix = torch.tensor([3,1,0,4,2])
        rows,a = plans(bank,ix,ids,s,e)
        rows = {r['tag']:r for r in rows}
        self.assertTrue(all((r['total'],r['feasible'],r['can_offset'])==(5,4,3)
                            for r in rows.values()))
        self.assertEqual(rows['original']['ready'],4)
        self.assertEqual(a['free']['index'].tolist(),[1,2,3,4])
        self.assertEqual(a['matched']['index'].tolist(),[1,2,3])
        self.assertEqual(a['consistent']['index'].tolist(),[1,2,3])
        self.assertEqual(a['matched']['pair'].tolist(),[[2,3],[0,1],[9,8]])
        self.assertEqual(a['consistent']['pair'].tolist(),[[3,2],[0,1],[9,8]])
        self.assertEqual(rows['matched']['affected'],2)
        self.assertEqual(rows['consistent']['affected'],0)
        self.assertEqual(rows['consistent']['flips'],2)
        self.assertEqual(rows['consistent']['upper'],3)


if __name__=='__main__':
    unittest.main()
