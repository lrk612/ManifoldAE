"""Endpoint observability and residual ratios on analytically tractable crossings."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from arc_search import pack
    from trust_corners import corners


class CornersTests(unittest.TestCase):
    def setUp(self):
        # Keep x, drop y. Equal x and different y gives a residual ratio of exactly 1.
        def gate(h):
            return torch.stack([.5*(h[:,0]>=2.),h[:,0]*0.],1)
        expert = SimpleNamespace(encoder=lambda h:h[:,:1],decoder=lambda z:torch.cat([z,0.*z],1))
        ae = SimpleNamespace(encode=lambda x,t:x/t,decode=lambda y:y)
        self.net = SimpleNamespace(autoencoder=ae,moe=SimpleNamespace(experts=[None,expert],gate=gate))
        tracks = torch.tensor([
            [[-1.,0.],[1.,0.]],
            [[-.5,.0625],[.5,.0625]],  # full clean despite the crossing
            [[-.5,.125],[.5,.125]],    # point only
            [[-1.,.0625],[.5,.0625]],  # secant only
            [[.5,.125],[1.,.125]],     # both
            [[2.,.0625],[1.,.0625]],   # partial, one violated
            [[2.,.0625],[3.,.0625]],   # no corner inside on second edge
            [[-1.,0.],[1.+1.e-13,0.]], # partial, duplicate or near duplicate
        ],dtype=torch.double)
        self.packed = pack([tracks[:3],tracks[3:]])
        self.pair = torch.tensor([[0,i] for i in range(1,len(tracks))])
        self.p = tracks.new_tensor([[0.,0.],[0.,.0625]]).repeat(len(self.pair),1,1)

    def test_each_count_is_per_root(self):
        result = corners(self.net,1,self.packed,self.pair,self.p,.5)
        self.assertEqual(result,dict(roots=7,none=1,partial=2,full=4,violated=3,
                                    full_violated=2,full_point=2,full_clean=1,
                                    code_gap_max=0.,decode_gap_max=0.,ratio_error_max=0.))

    def test_no_roots(self):
        result = corners(self.net,1,self.packed,self.pair[:0],self.p[:0],.5)
        self.assertEqual(len(result),11)
        self.assertEqual(set(result.values()),{0})

    def test_inexact_root_and_repeated_pair_across_batches(self):
        pair = self.pair[:1].repeat(257,1)
        p = self.p[:1].repeat(257,1,1)
        p[-1,1] = p.new_tensor([-3.,4.])
        result = corners(self.net,1,self.packed,pair,p,.5)
        self.assertEqual(result['full_clean'],257)
        self.assertAlmostEqual(result['code_gap_max'],3.)
        self.assertAlmostEqual(result['decode_gap_max'],1.5)
        self.assertAlmostEqual(result['ratio_error_max'],1.-4./5.)

    def test_point_threshold_is_strict_and_gap_is_double_precision(self):
        # Two perpendicular edges, separated vertically but crossing in the code plane.
        self.net.moe.experts[1] = SimpleNamespace(
            encoder=lambda h:h[:,:2],decoder=lambda z:torch.cat([z,0.*z[:,:1]],1))
        tracks = self.p.new_tensor([[[.5,0.,0.],[1.5,0.,0.]],
                                    [[1.,-1.,.0625],[1.,1.,.0625]]])
        p = tracks.mean(1)[None]
        p[0,1,0] += 2.**-40
        result = corners(self.net,1,pack([tracks]),self.pair[:1],p,.8)
        self.assertEqual(result['full_clean'],1)
        self.assertAlmostEqual(result['code_gap_max'],2.**-40,places=15)
        self.assertAlmostEqual(result['decode_gap_max'],.8*2.**-40,places=15)
        self.assertEqual(result['ratio_error_max'],0.)

    def test_invalid_roots(self):
        for bad in (self.p.float(),self.p*0.,self.p*float('nan')):
            with self.assertRaises(ValueError):
                corners(self.net,1,self.packed,self.pair,bad,.5)


if __name__=='__main__':
    unittest.main()
