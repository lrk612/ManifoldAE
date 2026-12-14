"""Tangent estimates and one-plane residuals in double precision."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from rank_core import frames,geometry


class FrameTests(unittest.TestCase):
    def test_centered_plane_with_offset_and_coincident_queries(self):
        # The four valid points span a translated plane away from the query.
        p = torch.tensor([[5.,-2.,1.]],dtype=torch.double)
        local = p+p.new_tensor([[1.,0.,3.],[-1.,0.,3.],[0.,2.,3.],[0.,-2.,3.]])
        ref = torch.cat([p,p,local,p+10])
        axes,gap = frames(ref,p.expand(257,-1),2,4)
        self.assertEqual(axes.shape,(257,3,2))
        proj = p.new_tensor([[1.,0.,0.],[0.,1.,0.],[0.,0.,0.]])
        torch.testing.assert_close(axes@axes.transpose(1,2),proj.expand(257,-1,-1))
        torch.testing.assert_close(gap,p.new_ones(257))

    def test_spectral_gap_uses_singular_values(self):
        p = torch.zeros(1,3,dtype=torch.double)
        for height in (0.,.5,2.):
            offsets = p.new_tensor([3.,2.,height]).diag()
            # Translate all six points so even the zero offsets remain valid.
            ref = torch.cat([offsets+5,-offsets+5,p])
            _,gap = frames(ref,p,2,6)
            torch.testing.assert_close(gap,p.new_tensor([1.-height/2.]))

    def test_too_few_neighbors_and_deficient_local_rank(self):
        p = torch.zeros(1,3,dtype=torch.double)
        line = p.new_tensor([[1.,0.,0.],[2.,0.,0.],[3.,0.,0.]])
        with self.assertRaises(ValueError):
            frames(torch.cat([line,p]),p,2,3)
        with self.assertRaises(ValueError):
            frames(torch.cat([line[:2],p,p]),p,2,3)


class RankGeometryTests(unittest.TestCase):
    def setUp(self):
        self.eye = torch.eye(4,dtype=torch.double)
        self.plane = self.eye[None,:,:2]
        self.same = torch.stack([self.plane,self.plane],1)

    def test_exact_plane_and_parallel_layers(self):
        # The two cases differ only in the direction of the chord.
        w = self.eye[[0,2]]*7
        q = geometry(self.same.expand(2,-1,-1,-1),w,self.plane.expand(2,-1,-1))
        zeros = w.new_zeros(2)
        for key in ('pair','turn','tangent','waste'):
            torch.testing.assert_close(q[key],zeros,atol=5.e-8,rtol=0.)
        for key in ('normal','chord','extra'):
            torch.testing.assert_close(q[key],w.new_tensor([0.,1.]))
        for key in ('tail','actual'):
            torch.testing.assert_close(q[key].square(),w.new_tensor([0.,.2]))

    def test_distinct_tangents_with_and_without_an_additional_direction(self):
        # Shared e1, distinct e2 and e3. Only the second chord adds another direction.
        other = self.eye[None,:,[0,2]]
        pair = torch.stack([self.plane,other],1).expand(2,-1,-1,-1)
        w = self.eye[[0,3]]
        q = geometry(pair,w)
        torch.testing.assert_close(q['turn'].square(),w.new_full((2,),.5))
        torch.testing.assert_close(q['pair'].square(),w.new_full((2,),.25))
        torch.testing.assert_close(q['tail'].square(),w.new_tensor([.2,.4]))
        torch.testing.assert_close(q['extra'],w.new_tensor([0.,1.]))
        self.assertNotIn('waste',q)

    def test_waste_measures_excess_squared_error_without_rms_scaling(self):
        # This decoder keeps the chord but discards e2 in both tangent frames.
        q = geometry(self.same,self.eye[2:3],self.eye[None,:,[0,2]])
        torch.testing.assert_close(q['chord'],self.eye.new_zeros(1))
        torch.testing.assert_close(q['tangent'].square(),self.eye.new_tensor([.5]))
        torch.testing.assert_close(q['actual'].square(),self.eye.new_tensor([.4]))
        torch.testing.assert_close(q['waste'],self.eye.new_ones(1))

    def test_independent_basis_rotations_and_reversed_chords(self):
        rng = torch.Generator().manual_seed(531)
        def orthogonal(*shape):
            return torch.linalg.qr(torch.randn(*shape,dtype=torch.double,generator=rng)).Q
        basis = orthogonal(9,2,7,3)
        plane = orthogonal(9,7,3)
        w = torch.randn(9,7,dtype=torch.double,generator=rng)
        a = geometry(basis,w,plane)
        b = geometry(basis.flip(1)@orthogonal(9,2,3,3),-4*w,plane@orthogonal(9,3,3))
        for key in a:
            torch.testing.assert_close(a[key],b[key],rtol=1.e-10,atol=1.e-10)
        # Verify the Gram implementation independently against the full SVD.
        v = torch.cat([*basis.unbind(1),(w/w.norm(dim=1,keepdim=True))[:,:,None]],2)
        optimum = torch.linalg.svdvals(v)[:,3:].square().sum(1)
        torch.testing.assert_close(7*a['tail'].square(),optimum)
        torch.testing.assert_close(7*a['actual'].square()-optimum,a['waste'])

    def test_reject_missing_direction_or_wrong_decoder_dimension(self):
        with self.assertRaises(ValueError):
            geometry(self.same,self.eye.new_zeros(1,4))
        with self.assertRaises(ValueError):
            geometry(self.same,self.eye[0:1],self.plane[:,:,:1])


if __name__=='__main__':
    unittest.main()
