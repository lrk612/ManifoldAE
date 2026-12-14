"""Length matching never takes either member of a colliding pair as a control."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from corridor_match import control,summarize


class DirectionControlTests(unittest.TestCase):
    def test_exclude_both_runs_and_match_length(self):
        anchor = torch.zeros(3,2)
        target = torch.tensor([[1.,0.],[2.,0.],[3.,0.]])
        frames = torch.tensor([[1.,0.],[0.,1.],[0.,1.04],[1.09,0.],[2.,0.]])
        source = torch.tensor([0,1,2,3,1])
        excluded = torch.tensor([[0,1],[0,2],[2,3]])
        for block in (1,5):
            j,ok = control(anchor,target,frames,excluded,source,block)
            self.assertEqual(ok.tolist(),[True,True,False])
            self.assertEqual(j[ok].tolist(),[2,4])
        _,ok = control(anchor,target,frames[:0],excluded,source[:0])
        self.assertFalse(ok.any())

    def test_equal_projection_and_missing_comparisons(self):
        r = summarize([torch.tensor([[.25,.25,0.,.25,.25,0.,0.],
                                     [.01,.99,.04,.02,1.,.01,.01]]),torch.empty(0,7)])
        self.assertEqual(r['low_both'],1)
        self.assertEqual((r['matched'],r['case_low'],r['control_low'],r['smaller']),(2,1,0,1))
        with self.assertRaises(ValueError):
            summarize([torch.empty(0,7)])
        with self.assertRaises(ArithmeticError):
            summarize([torch.tensor([[.9,.8,0.,.1,.8,.05,0.]])])

    def test_disallow_coincident_endpoints(self):
        a = torch.zeros(2,3)
        with self.assertRaises(ValueError):
            control(a,a,a,torch.zeros(2,2,dtype=torch.long),torch.arange(2))


if __name__=='__main__':
    unittest.main()
