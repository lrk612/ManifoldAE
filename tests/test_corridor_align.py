"""Time alignment and matched chart selection for transverse chords."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from corridor_align import aligned,closest,common,prepare
    from corridor_fit import temporal


class CorridorAlignTests(unittest.TestCase):
    def test_line_projection_clamps_and_handles_constant_segment(self):
        a = torch.tensor([[1.,1.]]*4)
        d = torch.tensor([[2.,2.]]*3+[[0.,0.]])
        x = torch.tensor([[2.,1.],[0.,-1.],[4.,6.],[2.,2.]])
        p = aligned(x,(a,a+d,d,d))
        torch.testing.assert_close(p,torch.tensor([[1.5,1.5],[1.,1.],[3.,3.],[1.,1.]]))

    def test_both_directions_and_no_bridge_at_track_endpoints(self):
        # The frames immediately outside the horizontal track are exact matches
        # for the two out-of-range queries. Neither belongs to the track.
        runs = [torch.tensor([[[.25,1.],[1.75,1.],[2.5,1.],[-.5,1.]]]),
                torch.tensor([[[0.,0.],[1.,0.],[2.,0.]]]),
                torch.tensor([[[2.5,1.],[3.,1.]]])]
        x = torch.cat([u[0] for u in runs])
        j = torch.tensor([5,5,6,4,0,1,2,6,6])
        p = closest(x,temporal(runs),j)
        torch.testing.assert_close(p[:4],torch.tensor([[.25,0.],[1.75,0.],[2.,0.],[0.,0.]]))

    def test_curved_alignment_never_increases_separation(self):
        rng = torch.Generator().manual_seed(103)
        runs = [torch.randn(3,12,4,generator=rng,dtype=torch.double)]
        x,y,p = prepare(runs)
        old,new = (x-y).norm(dim=1),(x-p).norm(dim=1)
        self.assertTrue((new<=old+1.e-12).all())
        self.assertTrue((new<old-1.e-3).any())

    def test_common_requires_all_three_points_and_distinct_endpoints(self):
        scores = torch.zeros(5,3,2)
        # Exactly .5 excludes chart 1 at the anchor, frame or projection.
        scores[torch.arange(3),torch.arange(3),0] = .5
        x = torch.tensor([[[0.],[2.],[1.]]]*5)
        x[4,2] = 0.
        i,k = common(scores,x,1.)
        self.assertEqual(i.tolist(),[0,1,2,3,3])
        self.assertEqual(k.tolist(),[0,0,0,0,1])
        x[0,2] = 2.1
        with self.assertRaises(ArithmeticError):
            common(scores,x,1.)


if __name__=='__main__':
    unittest.main()
