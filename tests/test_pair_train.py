"""Check pair gradients and graph anchors without training a network."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import diags
from scipy.sparse.csgraph import connected_components
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from pair_pool import medoids,neighbors
    from pair_train import secant_loss


def value_grad(z,r,w,mode):
    z = z.detach().requires_grad_()
    loss = secant_loss(z,r,w,mode)
    return loss.detach(),torch.autograd.grad(loss,z)[0]


class PairTests(unittest.TestCase):
    def test_reversed_and_coincident_codes(self):
        r = torch.tensor([[[1.]],[[0.]]])
        w = torch.ones(2,1)
        # A short reversed pair is pushed farther in the wrong direction.
        _,short = value_grad(-.1*r,r,w,'distance')
        self.assertGreater(short[0].item(),0.)
        for z in (-r,torch.zeros_like(r)):
            loss,g = value_grad(z,r,w,'distance')
            if z[0].item()<0:
                self.assertEqual(loss.item(),0.)
            torch.testing.assert_close(g,torch.zeros_like(z))
            loss,g = value_grad(z,r,w,'direction')
            self.assertGreater(loss.item(),0.)
            self.assertLess(g[0].item(),0.)
            torch.testing.assert_close(g[1],-g[0])
            self.assertLess(secant_loss(z-.1*g,r,w,'direction'),loss)

    def test_perpendicular_separation_does_not_fix_order(self):
        r = torch.tensor([[[3.,4.]],[[0.,0.]]],dtype=torch.double)
        z = r.new_tensor([[[-4.,3.]],[[0.,0.]]])
        loss,g = value_grad(z,r,r.new_ones(2,1),'direction')
        self.assertAlmostEqual(loss.item(),2.5**2/(25+.05**2))
        torch.testing.assert_close(g[0],-r[0]/(25+.05**2))

    def test_rotation_and_pair_exchange(self):
        r = torch.tensor([[[1.,2.]],[[2.,-1.]],[[0.,0.]],[[1.,1.]]],dtype=torch.double)
        z = .1*r
        w = r.new_tensor([[.3],[.9],[.6],[.8]])
        Q = r.new_tensor([[.6,-.8],[.8,.6]])
        for mode in ('distance','direction'):
            loss,g = value_grad(z,r,w,mode)
            other,v = value_grad(z.roll(2,0)@Q,r.roll(2,0)@Q,w.roll(2,0),mode)
            torch.testing.assert_close(other,loss)
            torch.testing.assert_close(v,g.roll(2,0)@Q)

    def test_disjoint_support_and_zero_reference(self):
        r = torch.tensor([[[1.],[2.],[3.]],[[0.],[0.],[3.]]])
        w = torch.tensor([[1.,0.,1.],[0.,1.,1.]])
        for mode in ('distance','direction'):
            loss,g = value_grad(-.1*r,r,w,mode)
            self.assertEqual(loss.item(),0.)
            torch.testing.assert_close(g,torch.zeros_like(r))

    def test_medoids_on_path(self):
        path = diags([np.ones(10)]*2,[-1,1],format='csr')
        self.assertEqual(medoids(path,1,5),[5])
        ids = medoids(path,2,5)
        self.assertEqual(ids,medoids(path,2,5))
        self.assertLess(min(ids),5)
        self.assertGreater(max(ids),5)

    def test_neighbors_connect_separated_groups(self):
        x = np.r_[np.arange(24),100+np.arange(24)][:,None]
        _,adj = neighbors(x,1)
        self.assertEqual(connected_components(adj,return_labels=False),1)
        self.assertEqual((adj-adj.T).nnz,0)
        self.assertGreater(adj[:24,24:].nnz,0)


if __name__=='__main__':
    unittest.main()
