"""Counterfactual perturbations and the physical field metric."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from echo_motion import displacement,points
    from echo_basis import basis,switches


class EchoMotionTest(unittest.TestCase):
    def test_change_of_coordinates(self):
        j = torch.tensor([[[1.,.4],[.2,1.]],[[.5,3.],[1.,-1.]]],dtype=torch.double)
        x = torch.tensor([[.2,0.],[.1,-.23]],dtype=j.dtype)
        true = x.clone()
        true[1,0] += .03
        for reparam in [torch.eye(2,dtype=j.dtype),j.flip(0)]:
            a = reparam@j
            residual,_ = displacement(a,(a@x.unsqueeze(-1)).squeeze(-1),true)
            torch.testing.assert_close(residual,x.new_tensor([0.,.03]))
        with self.assertRaises(ValueError):
            displacement(torch.zeros_like(j),x,true)

    def test_normal_directions(self):
        x,b,p = points('klein')
        for name in ('native','outside'):
            expected = b.mT@p[name].unsqueeze(-1)
            torch.testing.assert_close(expected,torch.zeros_like(expected),atol=1.e-11,rtol=0)
        for name in ('native','outside','tangent'):
            torch.testing.assert_close(p[name].norm(dim=1),x.new_full((len(x),),.01))
        self.assertTrue(torch.equal(p['ambient'],points('klein')[-1]['ambient']))

    def test_basis_and_edges(self):
        x = torch.randn(70,64)
        torch.testing.assert_close(basis(x),torch.eye(64))
        p = basis(torch.cat([x,torch.zeros(70,3)],1))
        y = torch.zeros(70,2,67)
        y[:,1] = .02
        y[2,0] = .08
        # Expert 0 is only wrong at the right endpoint of the first transition.
        owner = torch.tensor([0,0,1,1]+[0]*66)
        result = switches(y,owner,torch.zeros_like(y[:,0]),1.)
        self.assertEqual((result['switches'],result['both_ok'],result['failed']),(2,1,0))
        self.assertAlmostEqual(result['worst_error'],.08,places=6)
        self.assertAlmostEqual(result['gap_max'],.06,places=6)
        torch.testing.assert_close(p.T@p,torch.eye(64),atol=5.e-6,rtol=1.e-5)
        with self.assertRaises(ValueError):
            basis(x[:,:32])
