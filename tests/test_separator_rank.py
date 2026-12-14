"""Check prospective risk ranking and the identity of an unordered edge pair."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from separator_rank import keys,top_hits


class SeparatorRankTests(unittest.TestCase):
    def test_low_scores_first_with_stable_ties_at_cutoff(self):
        score = torch.tensor([2.,-1.,-1.,3.,0.],dtype=torch.double)
        positive = torch.tensor([False,True,False,True,True])
        for count,expected in enumerate([1,1,2,2,3],1):
            hits = top_hits(score,positive,count)
            self.assertIs(type(hits),int)
            self.assertEqual(hits,expected)
        tied = torch.zeros(33,dtype=torch.double)
        self.assertEqual(top_hits(tied,torch.arange(33)<4,4),4)

    def test_group_midpoints_and_ties_within_and_between_groups(self):
        score = torch.tensor([50.,1.,50.,0.,40.,-100.],dtype=torch.double)
        group = torch.tensor([9,2,9,2,9,6])
        # Midpoints in source order are 1/2, 3/4, 5/6, 1/4, 1/6, 1/2.
        order = [4,3,0,5,1,2]
        for i in range(len(score)):
            positive = torch.arange(len(score))==i
            for count in range(1,len(score)+1):
                hits = top_hits(score,positive,count,group)
                self.assertIs(type(hits),int)
                self.assertEqual(hits,int(i in order[:count]))

    def test_keys_keep_experts_distinct_and_ignore_edge_order(self):
        k = torch.tensor([0,0,1,0,4])
        pair = torch.tensor([[0,4],[4,0],[0,4],[1,4],[49999,1]])
        result = keys(k,pair,50000)
        expected = torch.tensor([4,4,2500000004,50004,10000099999])
        torch.testing.assert_close(result,expected)
        torch.testing.assert_close(keys(k,pair.flip(1),50000),expected)

    def test_reject_self_pairs_and_out_of_bounds_edges(self):
        for bad in ([1,1],[-1,2],[1,-1],[4,0],[0,4]):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                keys(torch.tensor([0,1]),torch.tensor([[0,3],bad]),4)


if __name__=='__main__':
    unittest.main()
