"""Closest segment points and separation witnessed in observation space."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from separator_geom import axis,gap,nearest


class SeparatorGeometryTests(unittest.TestCase):
    def test_skew_and_intersecting_segments_have_interior_minima(self):
        edges = torch.tensor([[[[-1.,0.,0.],[3.,0.,0.]],
                               [[-3.,-3.,h],[1.,1.,h]]] for h in (2.,0.)],dtype=torch.double)
        torch.testing.assert_close(nearest(edges),edges.new_tensor([[.25,.75],[.25,.75]]))
        n,d = axis(edges)
        torch.testing.assert_close(n,edges.new_tensor([[0.,0.,1.],[0.,0.,0.]]))
        torch.testing.assert_close(d,edges.new_tensor([2.,0.]))

    def test_clamped_endpoint_and_corner(self):
        edges = torch.tensor([[[[0.,0.],[4.,0.]],[[1.,2.],[1.,3.]]],
                              [[[0.,0.],[2.,0.]],[[8.,4.],[5.,4.]]]])
        torch.testing.assert_close(nearest(edges),edges.new_tensor([[.25,0.],[1.,1.]]))
        n,d = axis(edges)
        torch.testing.assert_close(n,edges.new_tensor([[0.,1.],[.6,.8]]))
        torch.testing.assert_close(d,edges.new_tensor([2.,5.]))

    def test_parallel_and_zero_length_edges(self):
        # Closest parameters can be nonunique. The displacement is unique.
        edges = torch.tensor([[[[0.,0.],[4.,0.]],[[3.,2.],[1.,2.]]],
                              [[[0.,0.],[4.,0.]],[[2.,0.],[6.,0.]]],
                              [[[1.,3.],[1.,3.]],[[0.,0.],[4.,0.]]],
                              [[[1.,0.],[1.,0.]],[[4.,4.],[4.,4.]]],
                              [[[1.,1.],[1.,1.]],[[1.,1.],[1.,1.]]]],dtype=torch.double)
        t = nearest(edges)
        self.assertEqual(t.shape,(len(edges),2))
        self.assertTrue(((0.<=t)&(t<=1.)).all())
        a,b = edges.unbind(2)
        x,y = (a+(b-a)*t[...,None]).unbind(1)
        torch.testing.assert_close(y-x,edges.new_tensor([[0.,2.],[0.,0.],[0.,-3.],[3.,4.],[0.,0.]]))
        n,d = axis(edges)
        torch.testing.assert_close(d,edges.new_tensor([2.,0.,3.,5.,0.]))
        torch.testing.assert_close(n,edges.new_tensor([[0.,1.],[0.,0.],[0.,-1.],[.6,.8],[0.,0.]]))

    def test_axis_separates_both_segments_in_any_order(self):
        rng = torch.Generator().manual_seed(17)
        edges = torch.randn(64,2,2,9,dtype=torch.double,generator=rng)
        n,d = axis(edges)
        torch.testing.assert_close(n.norm(dim=1),torch.ones_like(d))
        torch.testing.assert_close(gap(edges,n),d)
        # Reversing endpoints preserves the direction. Swapping edges reverses it.
        for dim,sign in ((2,1),(1,-1)):
            m,r = axis(edges.flip(dim))
            torch.testing.assert_close(m,sign*n)
            torch.testing.assert_close(r,d)

    def test_interior_sample_can_break_an_endpoint_margin(self):
        samples = torch.tensor([[[[0.,1.],[4.,3.],[1.,2.]],
                                 [[3.,4.],[6.,5.],[2.,3.]]]],requires_grad=True)
        n = samples.new_tensor([[1.,0.]])
        torch.testing.assert_close(gap(samples[:, :, ::2],n),samples.new_tensor([1.]))
        # The offending points have different time indices on the two edges.
        value = gap(samples,n)
        torch.testing.assert_close(value,samples.new_tensor([-2.]))
        value.sum().backward()
        expected = torch.zeros_like(samples)
        expected[0,0,1] = -n[0]
        expected[0,1,2] = n[0]
        torch.testing.assert_close(samples.grad,expected)


if __name__=='__main__':
    unittest.main()
