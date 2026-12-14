"""Check winding on sampled curves against signed line segment crossings."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from edge_degree import measure


def crossing(n):
    return torch.tensor([[[-1.,0.],[1.,0.]],[[0.,-1.],[0.,1.]]],
                        dtype=torch.double).repeat(n,1,1,1)


class EdgeDegreeTests(unittest.TestCase):
    def test_orientation_disjoint_and_cancelling_intersections(self):
        z = crossing(3)
        z[1,1] = z[1,1].flip(0)
        z[2,1,:,0] += 2.
        stats = measure(z)
        self.assertTrue(stats['valid'].all())
        torch.testing.assert_close(stats['degree'],torch.tensor([-1,1,0]))
        torch.testing.assert_close(stats['radius'],torch.ones(3,dtype=torch.double))
        # Two opposite crossings cancel, even with repeated samples on a curve.
        z = z.new_tensor([[[[-2.,0.],[-2.,0.],[2.,0.]],[[-1.,-1.],[0.,1.],[1.,-1.]]]])
        stats = measure(z)
        self.assertTrue(stats['valid'].item())
        self.assertEqual(stats['degree'].item(),0)

    def test_boundary_segment_clearance_and_nonfinite_rows(self):
        z = crossing(5)
        z[0,1,:,0] = 1.  # The first arc ends strictly inside a segment of the second.
        z[1,1,:,0] = 1.-1.e-14
        z[2,1,:,0] = 1.-1.e-6
        z[3,0,0,0] = float('nan')
        z[4,1,1,1] = float('inf')
        result = measure(z)
        self.assertEqual(result['valid'].tolist(),[False,False,True,False,False])
        self.assertEqual(result['radius'][0].item(),0.)
        self.assertAlmostEqual(result['radius'][2].item(),1.e-6)
        self.assertFalse(measure(crossing(5),z)['stable'].any())

    def test_stability_uses_strict_bound_on_whole_difference_boundary(self):
        ref = crossing(5)
        z = ref.clone()
        z[0,0,:,1] += .25
        z[1,0,:,0] *= 2.  # Drift equals the clearance, with unchanged winding.
        z[2,0,:,0] *= 3.
        z[3] += 10.  # Common translations cancel exactly in the difference.
        z[4,0,:,0] += 1.
        self.assertEqual(measure(z,ref)['stable'].tolist(),[True,False,False,True,False])
        ref = ref[:1,:,[0,0,1]].clone()
        z = ref.clone()
        z[0,0,1,0] = .25  # An interior sample moves beyond the clearance.
        self.assertTrue(measure(z)['valid'].item())
        self.assertFalse(measure(z,ref)['stable'].item())

    def test_signed_intersection_number(self):
        z = torch.randn(48,2,7,2,generator=torch.Generator().manual_seed(72),dtype=torch.double)
        a,b = z.unbind(1)
        u,v = a.diff(dim=1)[:,:,None],-b.diff(dim=1)[:,None,:]
        jac = torch.stack(torch.broadcast_tensors(u,v),dim=-1)
        rhs = b[:,None,:-1]-a[:,:-1,None]
        t = torch.linalg.solve(jac,rhs.unsqueeze(-1)).squeeze(-1)
        hit = ((t>0)&(t<1)).all(-1)
        number = (hit*torch.linalg.det(jac).sign()).sum((1,2)).long()
        result = measure(z)
        self.assertTrue(result['valid'].all())
        torch.testing.assert_close(result['degree'],number)

    def test_empty_batch_and_bad_grid(self):
        z = crossing(0)
        for v in measure(z,z).values():
            self.assertEqual(tuple(v.shape),(0,))
        for bad in (z.float(),z[:,:,:1],z[:,0],z[:,:,:,:1]):
            with self.assertRaises(ValueError):
                measure(bad)
        with self.assertRaises(ValueError):
            measure(z,crossing(1))


if __name__=='__main__':
    unittest.main()
