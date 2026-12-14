"""Test symmetric tangent targets, physical kernel derivatives and training support."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import bounded_shift as shift
    import midplane
    from verify import encode
    from step_eval import explicit,same_cover


class PlaneTests(unittest.TestCase):
    def setUp(self):
        eye = torch.eye(4,dtype=torch.double)
        self.Q = eye[:,:2]
        angles = eye.new_tensor([.2,.6])
        self.P = self.Q*angles.cos()+eye[:,2:]*angles.sin()
        self.M = self.Q*(angles/2).cos()+eye[:,2:]*(angles/2).sin()
        self.rotation = eye.new_tensor([[.6,.8],[.8,-.6]])

    def test_midpoint_subspace_is_symmetric_and_independent_of_frames(self):
        for a,b in ((self.Q,self.P),(self.P,self.Q@self.rotation),
                    (self.Q@self.rotation,self.P@self.rotation)):
            u,v,m,c = midplane.halfway(a[None],b[None])
            torch.testing.assert_close(m@m.mT,(self.M@self.M.T)[None])
            torch.testing.assert_close(m.mT@m,self.Q.new_tensor([[[1.,0.],[0.,1.]]]))
            torch.testing.assert_close((m-u).norm(dim=1),(m-v).norm(dim=1))
            torch.testing.assert_close(c,self.Q.new_tensor([[.2,.6]]).cos())

    def test_kernel_derivative_and_weighted_normal_equations(self):
        t = torch.linspace(-1,1,50,dtype=torch.double)
        y = torch.stack([t,t.sin(),t.cos(),t.square()],1)
        x = y+.02*y.sin()
        basis = shift.design(y)
        origin,width,c,A,gram,chol = basis
        ids = torch.arange(0,len(y),2)
        u,v,m,p = midplane.halfway(self.Q.expand(len(ids),4,2),self.P.expand(len(ids),4,2))
        E = midplane.design_rows(basis,y,ids,u)
        for k in range(2):
            def features(q):
                return shift.kernel((q-origin)/width,c)
            _,diff = torch.func.jvp(features,(y[ids],),(u[:,:,k],))
            torch.testing.assert_close(E[:,k],diff)
        degree = torch.ones_like(t)
        degree[ids[1::2]] = 2
        plain,updated,stats = midplane.solve(basis,x,y,[(ids,u,m,p)],degree)
        self.assertLessEqual(stats['after'],.50000001)
        self.assertEqual(stats['pairs'],len(ids))
        # Check stationarity before the global rescaling.
        W = (updated.coeff/stats['shrink']).requires_grad_(True)
        error = (A@W-(x-y)).square().sum()+.01*A.square().sum(0).mean()*(W*(gram@W)).sum()
        w = (width*p).square()/(2*degree[ids,None])
        error = error+(w*(E@W-(m-u).mT).square().sum(-1)).sum()
        torch.testing.assert_close(torch.autograd.grad(error,W)[0],torch.zeros_like(W),atol=1.e-10,rtol=0.)
        original,without,row = midplane.solve(basis,x,y,[],degree)
        self.assertEqual(row['pairs'],0)
        for b in (without,original):
            torch.testing.assert_close(plain(y),b(y))

    def test_fixed_gate_and_decoding_of_each_expert(self):
        from test_curvature_step import CurvatureTests
        fixture = CurvatureTests()
        fixture.setUp()
        ref,x = fixture.ref,fixture.x
        models,log = midplane.compare(ref,x)
        self.assertEqual([r['pairs'] for r in log],[log[0]['pairs']]*2)
        self.assertGreater(log[0]['pairs'],0)
        old = shift.compare(ref,x)[0]['field']
        h = encode(ref,x)
        for a,b in zip(old.moe.experts,models['field'].moe.experts):
            torch.testing.assert_close(a.decoder.shift.coeff,b.decoder.shift.coeff)
            torch.testing.assert_close(a(h)[1],b(h)[1])
        same_cover(models,x,.65)
        for model in models.values():
            explicit(model,x,.65)


if __name__=='__main__':
    unittest.main()
