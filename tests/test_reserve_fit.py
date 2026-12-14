"""CPU controls for paired receiver choice and inverse fitting at a fixed chart code."""
from itertools import product
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import reserve_fit as fit


class ReserveFitTests(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(331)
        self.tensor = lambda value:torch.tensor(value,dtype=torch.double)

    def test_assignment_against_exhaustive_pairs(self):
        for K in (2,3,6):
            # Discrete errors deliberately include ties in both objectives.
            errors = torch.randint(9,(41,2,K),generator=self.gen).double()/100
            original = errors.clone()
            labels = torch.randint(K,(len(errors),),generator=self.gen)
            chosen = fit.assign(errors,labels)
            for (a,b),k,(i,j) in zip(errors.tolist(),labels.tolist(),chosen.tolist()):
                def score(u,v):
                    return max(a[u],b[v]),a[u]+b[v]
                best = min(score(u,v) for u,v in product(range(K),repeat=2) if (u,v)!=(k,k))
                self.assertNotEqual((i,j),(k,k))
                self.assertEqual(score(i,j),best)
            self.assertTrue(torch.equal(errors,original))

    def test_worst_tie_and_reuse_of_another_expert(self):
        err = self.tensor([[[.01,.05],[.03,.05]],[[.03,.05],[.01,.05]],
                           [[.20,.01],[.10,.02]],[[.04,.05],[.00,.049]]])
        # Last row prefers (.04,.049) to the smaller sum (.05,0).
        self.assertEqual(fit.assign(err,torch.zeros(4,dtype=torch.long)).tolist(),
                         [[0,1],[1,0],[1,1],[0,1]])

    def test_empty_and_constant_codes(self):
        p = self.tensor([[2.,-1.]]*20)
        empty = fit.kernels(p,p[:0],3)
        torch.testing.assert_close(empty(p),p.new_zeros(20,3))
        layer = fit.kernels(p,p[:7],3)
        self.assertEqual(layer.c.shape,(1,2))
        self.assertTrue(torch.isfinite(layer.W).all())
        torch.testing.assert_close(layer.r,self.tensor([.02]))
        torch.testing.assert_close(fit.design(layer,p),p.new_ones(20,1))
        layer.coef.copy_(self.tensor([[.2,-.4,.3]]))
        torch.testing.assert_close(layer(p),layer.coef.expand(20,3))

    def test_kernel_coordinates_and_output(self):
        z = torch.randn(19,2,dtype=torch.double,generator=self.gen)
        for p in (z[:1],z[:12]):
            layer = fit.kernels(p,z,4,limit=5)
            ref = z if len(p)<=2 else p
            torch.testing.assert_close(layer.mean,ref.mean(0))
            self.assertEqual(len(layer.c),5)
            self.assertTrue(((layer.r>=.02)&(layer.r<=.5)).all())
            u = (z-layer.mean)@layer.W
            phi = (-.5*((u[:,None]-layer.c)/layer.r[None,:,None]).square().sum(2)).exp()
            torch.testing.assert_close(fit.design(layer,z),phi)
            layer.coef.normal_(generator=self.gen)
            torch.testing.assert_close(layer(z),phi@layer.coef)

    def test_projection_with_radius_in_physical_units(self):
        W = self.tensor([[1.,2.],[3.,4.],[-2.,0.],[1.,0.]])
        residual = W+self.tensor([[3.,4.],[0.,2.],[0.,0.],[.3,.4]])
        B = torch.eye(4,dtype=W.dtype)
        target = self.tensor([2.,6.,1.,1.])
        anchor = self.tensor([1.,2.,3.,4.]).diag()
        # Only row 0 is outside. The radius is 2/2 and the distance is 5.
        wanted = W.clone()
        wanted[0] += self.tensor([2.4,3.2])
        actual = fit.step(B,residual,W,target,2.,anchor)
        torch.testing.assert_close(actual,wanted/(1+anchor.diag()[:,None]))
        torch.testing.assert_close(actual,fit.step(B,residual,W,3*target,6.,anchor))
        torch.testing.assert_close(fit.step(B[:0],residual[:0],W,target[:0],2.,anchor),W)

    def test_projection_cannot_increase_regularized_ball_loss(self):
        B,r,W = [torch.randn(*shape,dtype=torch.double,generator=self.gen)
                 for shape in ((17,4),(17,3),(4,3))]
        anchor = .03*torch.eye(4,dtype=B.dtype)+B[:2].T@B[:2]
        target = torch.rand(len(B),dtype=B.dtype,generator=self.gen)
        def loss(w):
            gap = ((r-B@w).norm(dim=1)-target/1.7).relu()
            return gap.square().sum()+(w*(anchor@w)).sum()
        for _ in range(5):
            candidate = fit.step(B,r,W,target,1.7,anchor)
            self.assertLessEqual(loss(candidate),loss(W)+1.e-12)
            W = candidate

    def test_admissible_boundary_and_already_failing_rows(self):
        e = self.tensor([[1.,0.],[0.,0.],[1.1,0.]])
        for move,expected in [([0.,0.],1.),([1.,0.],1.),([-1.,0.],0.),
                              ([0.,1.],0.),([3.,0.],.999*2/3)]:
            d = self.tensor([move])
            self.assertAlmostEqual(fit.admissible(e[:1],d,1.),expected)
        d = self.tensor([[2.,0.],[0.,1.],[-20.,0.]])
        self.assertEqual(fit.admissible(e,d,1.),1.)
        self.assertEqual(fit.admissible(e[:0],d[:0],1.),1.)

    def test_same_scale_for_all_rows(self):
        e = self.tensor([[.6,0.],[0.,0.],[.7,0.]])
        d = self.tensor([[0.,2.],[0.,1.5],[-.2,0.]])
        # The first ray exits at sqrt(1-.6^2)/2. All rows use this limiting step.
        a = fit.admissible(e,d,1.)
        self.assertAlmostEqual(a,.999*.4)
        self.assertAlmostEqual(a,fit.admissible(e*5,d*5,5.))
        self.assertTrue(((e-a*d).norm(dim=1)<=1.).all())
        self.assertGreater((e-.401*d).norm(dim=1).max(),1.)
