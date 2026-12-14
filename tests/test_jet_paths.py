"""Local power coefficients, polynomial reproduction and packed run boundaries."""
from math import comb,prod
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from arc_search import pack
    from chart_boundary import interpolate
    from jet_paths import evaluate,hermite,stencil


class JetPathsTests(unittest.TestCase):
    def test_exact_polynomials_local_coefficients_and_derivatives(self):
        time = torch.arange(10,dtype=torch.double)
        grid = time.new_tensor([0.,.125,.375,.75,1.])[None,:,None]
        for degree in (1,3,5):
            # Interpolate all monomials simultaneously, then translate each to edge time.
            powers = torch.arange(degree+1)
            points,ids,_ = pack([(time[:,None]**powers)[None]])
            c = stencil(points,ids,degree)
            expected = torch.zeros_like(c)
            for n in range(degree+1):
                for j in range(n+1):
                    expected[:,j,n] = comb(n,j)*ids**(n-j)
            torch.testing.assert_close(c,expected,rtol=1.e-14,atol=1.e-13)
            for t in (grid,grid+torch.zeros(len(ids),1,1),time[1:,None]/10):
                u = ids[:,None,None]+t if t.ndim==3 else ids[:,None]+t
                x,v = evaluate(c,t)
                torch.testing.assert_close(x,u**powers,rtol=1.e-13,atol=1.e-13)
                torch.testing.assert_close(v,powers*u**(powers-1).clamp_min(0),
                                           rtol=1.e-13,atol=1.e-13)

    def test_shifted_stencils_on_long_short_and_adjacent_tracks(self):
        # One-hot frame IDs expose the contribution of every frame to every edge.
        lengths = [2,2,3,4,5,6,9]
        points = torch.eye(sum(lengths),dtype=torch.double)
        tracks = [points[:4].view(2,2,-1),*[q[None] for q in points[4:].split(lengths[2:])]]
        points,ids,_ = pack(tracks)
        for degree in (1,3,5):
            c = stencil(points,ids,degree)
            self.assertEqual(c.shape,(len(ids),degree+1,len(points)))
            torch.testing.assert_close(evaluate(c,0.)[0],points[ids],rtol=0.,atol=0.)
            torch.testing.assert_close(evaluate(c,1.)[0],points[ids+1],rtol=0.,atol=3.e-15)
            expected = torch.zeros_like(points[ids])
            start,row = 0,0
            for length in lengths:
                # Closest nodes to the midpoint, with no access to any other run.
                for j in range(length-1):
                    nodes = sorted(range(length),key=lambda i:abs(j+.5-i))[:degree+1]
                    for i in nodes:
                        expected[row,start+i] = prod((j+.375-k)/(i-k) for k in nodes if k!=i)
                    self.assertEqual(int(c[row,length:].count_nonzero()),0)
                    row += 1
                start += length
            x,_ = evaluate(c,.375)
            torch.testing.assert_close(x,expected,rtol=1.e-14,atol=1.e-15)

    def test_hermite_agrees_with_existing_evaluator(self):
        rng = torch.Generator().manual_seed(39)
        tracks = [torch.randn(2,n,7,dtype=torch.double,generator=rng) for n in (2,3,8)]
        packed = pack(tracks)
        c = hermite(packed)
        t = torch.rand(len(c),5,1,dtype=torch.double,generator=rng)
        x,v = evaluate(c,t)
        for j in range(t.size(1)):
            y,w = interpolate(packed[2],t[:,j],'hermite')
            torch.testing.assert_close(x[:,j],y,rtol=1.e-14,atol=1.e-14)
            torch.testing.assert_close(v[:,j],w,rtol=1.e-14,atol=1.e-14)

    def test_invalid_inputs_and_empty_batch(self):
        x = torch.ones(4,3)
        for ids,degree in [([0],2),([1,1],1),([-1],3),([3],5)]:
            with self.assertRaises(ValueError):
                stencil(x,torch.tensor(ids),degree)
        c = stencil(x,torch.empty(0,dtype=torch.long),5)
        self.assertEqual(c.shape,(0,6,3))
        for v in evaluate(c,torch.ones(1,5,1)):
            self.assertEqual(v.shape,(0,5,3))


if __name__=='__main__':
    unittest.main()
