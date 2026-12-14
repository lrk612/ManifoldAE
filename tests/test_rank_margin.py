"""Check separability claims without access to trained gates."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from rank_margin import conflicts,limits
    from rank_swap import calibrate


class MarginTests(unittest.TestCase):
    def test_scale_preserves_top_and_matches_total_memberships(self):
        s = torch.tensor([[1.,0.,-1.],[2.,6.,3.]])
        target = torch.tensor([[2.,1.6,0.],[.3,.2,.4]])
        scaled = s*calibrate(s,target)
        self.assertTrue(torch.equal(s.argmax(1),scaled.argmax(1)))
        def count(x):
            return int((x.amax(1,keepdim=True)-x<.5).sum())
        self.assertEqual(count(scaled),count(target))
        with self.assertRaises(ValueError):
            calibrate(s*0,target)

    def test_bias_is_exact_and_strict(self):
        # j=0, k=1. Row 2 attains contrast one exactly. Row 3 is blocked by expert 2.
        pairs = torch.tensor([[[2.,1.,0.],[0.,1.,0.]],
                              [[0.,1.,0.],[0.,3.,0.]],
                              [[1.,1.,0.],[0.,1.,0.]],
                              [[2.,1.,0.],[0.,1.,.6]]])
        s = pairs[:,:,None].expand(-1,-1,3,-1).clone()
        delta,bias,clear = limits(s,torch.tensor([[0,1]]*4))
        self.assertEqual(delta.tolist(),[2.,2.,1.,2.])
        self.assertEqual(bias.tolist(),[True,True,False,False])
        self.assertEqual(clear.tolist(),[True,False,False,False])
        s[1,0,1,0] -= 2.
        self.assertFalse(limits(s,torch.tensor([[0,1]]*4))[1][1])

    def test_matching_never_charges_one_pair_twice(self):
        vertices = torch.tensor([[0,10],[1,20],[9,30],[41,51]])
        labels = torch.tensor([[0,1],[1,0],[0,1],[0,1]])
        self.assertEqual(conflicts(vertices,labels),(3,3))
        self.assertEqual(conflicts(vertices[-1:],labels[-1:]),(0,1))
