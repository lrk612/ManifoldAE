"""Independent direct-SVD checks of the local transverse direction."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from jet_plane import transverse


class JetPlaneTests(unittest.TestCase):
    def test_blocks_match_direct_svd(self):
        g = torch.Generator().manual_seed(532)
        x,dx = torch.randn(2,517,7,generator=g,dtype=torch.double)
        ids = torch.randperm(len(x),generator=g)
        dy,share = transverse(x,dx,ids)
        self.assertEqual(share.shape,(len(x),))
        torch.testing.assert_close(dy.norm(dim=1),dx.norm(dim=1),atol=1.e-12,rtol=1.e-12)
        torch.testing.assert_close((dy*dx).sum(1),share*0,atol=1.e-12,rtol=0.)
        for i in (0,1,256,511,512,516):
            delta = x[(ids-ids[i]).abs()>1]-x[i]
            delta = delta[delta.norm(dim=1).argsort()[:16]]
            u = dx[i]/dx[i].norm()
            projected = delta@(torch.eye(7,dtype=x.dtype)-torch.outer(u,u))
            _,s,V = torch.linalg.svd(projected,full_matrices=False)
            self.assertAlmostEqual(float(share[i]),float(s[0]**2/s.square().sum()),places=12)
            self.assertAlmostEqual(float((dy[i]@V[0]).abs()),float(dx[i].norm()),places=12)

    def test_exclusion_center_and_short_neighborhood(self):
        # The closest points share an endpoint. The two valid displacements
        # have energies 4 and 1 about the given point, not about their centroid.
        x = torch.tensor([[0,0,0],[0,0,.01],[0,0,.02],[0,2,0],[0,0,1]],dtype=torch.double)
        dx = x.new_tensor([3.,0.,0.]).expand_as(x)
        ids = torch.tensor([10,11,9,13,14])
        for count in (2,16):
            dy,share = transverse(x,dx,ids,count)
            torch.testing.assert_close(dy[0].abs(),x.new_tensor([0,3,0]))
            self.assertAlmostEqual(float(share[0]),.8)
        dy,share = transverse(x,dx*0,ids)
        self.assertFalse(dy.any() or share.any())

    def test_near_line_threshold_is_relative(self):
        t = torch.arange(6,dtype=torch.double)
        x = torch.stack([t,1.e-9*t.square()],1)
        dx = x.new_tensor([1.,0.]).expand_as(x)
        ids = torch.arange(len(x))
        for factor in (1.e-4,1.e4):
            dy,share = transverse(x*factor,dx,ids)
            self.assertFalse(dy.any() or share.any())
        x[:,1] *= 1.e6
        _,share = transverse(x,dx,ids)
        torch.testing.assert_close(share,torch.ones_like(share))

    def test_no_eligible_neighbors(self):
        for n in (0,1,2):
            x = torch.randn(n,4,dtype=torch.double)
            dy,share = transverse(x,x,torch.arange(n))
            torch.testing.assert_close(dy,torch.zeros_like(x))
            torch.testing.assert_close(share,x.new_zeros(n))


if __name__=='__main__':
    unittest.main()
