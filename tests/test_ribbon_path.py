"""Check path TV, ownership changes and strict two-sided overlap."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from ribbon_path import diagnostics,excess


def binary(values):
    gap = torch.tensor(values,dtype=torch.double)
    return torch.stack((gap,torch.zeros_like(gap)),2)


class RibbonPathTests(unittest.TestCase):
    def test_monotone_transfer_and_stationary_edge(self):
        x = binary([[1.,.3,.1,-.3,-1.],[3.,3.,3.,3.,3.]])
        torch.testing.assert_close(excess(x),x.new_zeros(2))
        self.assertEqual(diagnostics(x),dict(edges=2,hidden=0,multi=0,changes=1,thin=0,excess=0.))

    def test_hidden_counts_each_return_change_not_edge(self):
        p = torch.tensor([[.6,.4,.6,.4,.6],[.6,.4,.6,.4,.3]],dtype=torch.double)
        x = torch.stack((p,1.-p),2).log()
        torch.testing.assert_close(excess(x),x.new_tensor([.8,.4]))
        result = diagnostics(x)
        self.assertEqual((result['changes'],result['hidden'],result['multi']),(7,4,2))
        self.assertEqual(result['thin'],0)
        self.assertAlmostEqual(result['excess'],.6)

    def test_third_chart_detour_and_two_sided_threshold(self):
        p = torch.tensor([[[.8,.1,.1],[.5,.4,.1],[.1,.8,.1],
                           [.1,.4,.5],[.1,.1,.8]]],dtype=torch.double)
        x = p.log()
        torch.testing.assert_close(excess(x),x.new_tensor([.7]))
        stats = diagnostics(x)
        self.assertEqual((stats['changes'],stats['multi'],stats['hidden'],stats['thin']),(2,1,0,2))
        # A gap of exactly .5 at either end leaves the open overlap.
        y = binary([[.9,.5,-.1,-.3,-.8],[.8,.1,-.5,-.7,-.8],[.8,.49,-.49,-.6,-.9]])
        self.assertEqual(diagnostics(y)['thin'],2)

    def test_additive_shift_and_nonzero_gradient(self):
        x = torch.tensor([[[1.,2.,3.],[.2,1.1,-2.],[.9,-.1,.45],
                           [1.2,.6,-1.],[-.5,.2,.4]]],dtype=torch.double,requires_grad=True)
        p = x.softmax(2)
        tv = .5*(p.diff(dim=1).abs().sum((1,2))-(p[:,-1]-p[:,0]).abs().sum(1))
        y = excess(x)
        torch.testing.assert_close(y,tv)
        torch.testing.assert_close(y,excess(x+x.new_tensor([1.,-1.,4.,.8,3.]).view(1,5,1)))
        a, = torch.autograd.grad(y.sum(),x)
        b, = torch.autograd.grad(tv.sum(),x)
        torch.testing.assert_close(a,b)
        self.assertGreater(float(a.norm()),0.)

    def test_empty_single_expert_and_invalid_shapes(self):
        empty = torch.empty(0,5,3,requires_grad=True)
        y = excess(empty)
        self.assertEqual(y.shape,(0,))
        y.sum().backward()
        self.assertEqual(empty.grad.shape,empty.shape)
        self.assertEqual(diagnostics(empty),dict(edges=0,hidden=0,multi=0,changes=0,thin=0,excess=0.))
        self.assertEqual(diagnostics(torch.ones(2,5,1))['changes'],0)
        for x in (torch.zeros(2,5),torch.zeros(2,6,3),torch.zeros(2,5,0),torch.ones(2,5,3).long()):
            with self.assertRaises(ValueError):
                excess(x)
        with self.assertRaises(ValueError):
            diagnostics(torch.full((1,5,2),float('nan')))


if __name__=='__main__':
    unittest.main()
