"""Held-out central differences, observation planes and local inverse checks."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import jet_rank as rank


class JetRankTests(unittest.TestCase):
    def test_native_odd_frames_and_centered_velocities_per_run(self):
        for length,centers in [(2,[]),(3,[1]),(5,[1,3]),(6,[1,3]),(7,[1,3,5]),(8,[1,3,5])]:
            with self.subTest(length=length):
                t = torch.arange(length,dtype=torch.double)
                curve = torch.stack([t,t.square()],1)
                ids,x,dx = rank.samples(torch.stack([curve,1000.-2.*curve]))
                i = torch.tensor(centers,dtype=torch.long)
                v = torch.stack([torch.ones_like(t),2.*t],1)[i]
                torch.testing.assert_close(ids,torch.cat([i,i+length]))
                torch.testing.assert_close(x,torch.cat([curve[i],1000.-2.*curve[i]]))
                torch.testing.assert_close(dx,torch.cat([v,-2.*v]))

    def test_plane_excludes_shared_frames_but_not_adjacent_rows_from_other_runs(self):
        x = torch.tensor([[1.,0.,0.],[3.,2.,0.]],dtype=torch.double)
        dx = x.new_tensor([[3.,0.,0.],[-4.,0.,0.]])
        # Centers 1 and 3 use frame 2. No independent transverse displacement remains.
        Q,share = rank.plane(x,dx,torch.tensor([1,3]))
        self.assertFalse(share.any() or Q[:,1].any())
        # Last/first centers on length-five and length-six runs, then a masked center.
        for ids in ([3,6],[3,7],[1,5]):
            Q,share = rank.plane(x,dx,torch.tensor(ids))
            torch.testing.assert_close(share,x.new_ones(2))
            torch.testing.assert_close(Q[:,0],x.new_tensor([[1.,0.,0.],[-1.,0.,0.]]))
            torch.testing.assert_close(Q[:,1].abs(),x.new_tensor([[0.,1.,0.]]).expand_as(x))

    @torch.no_grad()
    def test_directional_errors_and_operator_norm_on_a_known_projection(self):
        # In the rotated plane both basis errors are <1, while one combination is lost.
        Q = torch.tensor([[[.8,0.,.6],[-.6,0.,.8]],[[1.,0.,0.],[0.,1.,0.]],
                          [[1.,0.,0.],[0.,0.,1.]]],dtype=torch.double)
        x = Q.new_tensor([[2.,3.,4.],[-1.,2.,0.],[0.,3.,.5]])
        expert = SimpleNamespace(encoder=lambda h:h[:,:2],decoder=lambda z:z)
        for scale in (1.,.25):
            P = Q.new_tensor([[scale,0.,0.],[0.,1.,0.],[0.,0.,0.]])
            ae = SimpleNamespace(encode=lambda y,t:y/t,decode=lambda z:z@P[:2]+3.)
            net = SimpleNamespace(autoencoder=ae,moe=SimpleNamespace(experts=[None,expert]))
            errors = rank.errors(net,1,x,Q)
            residual = Q@(P-torch.eye(3,dtype=x.dtype))
            expected = torch.linalg.svdvals(residual)[:,0]
            torch.testing.assert_close(errors[:,:2],residual.norm(dim=2),atol=1.e-14,rtol=1.e-14)
            torch.testing.assert_close(errors[:,2],expected,atol=1.e-14,rtol=1.e-14)
            if scale==1.:
                torch.testing.assert_close(errors[0],Q.new_tensor([.6,.8,1.]))
                self.assertGreater(float(errors[0,2]),float(errors[0,:2].max()))

    def test_strict_certification_and_bidirectional_changes(self):
        below = math.nextafter(1.,0.)
        peak = torch.tensor([below,1.,1.05,.5,1.06,1.],dtype=torch.double)
        values = torch.stack([.6*peak,.8*peak,peak],1)
        base = values.clone()
        base[:,2] = peak.new_tensor([1.,below,1.1,.99,.5,1.])
        r = rank.stats(values,base)
        self.assertEqual([r[k] for k in ('n','certified','lost','rescued')],[6,2,2,1])
        self.assertEqual(r['maximum'],1.06)
        for k,v in zip(('along','across','worst'),values.T):
            self.assertAlmostEqual(r[k],float(v.square().mean().sqrt()),places=14)
        for bad in (values[:0],values*float('nan'),values*float('inf')):
            with self.assertRaises(ValueError):
                rank.stats(bad,bad)


if __name__=='__main__':
    unittest.main()
