"""Independent primal, dual and tangent checks for coordinate trust regions."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from trust_solve import Budget,planes


class BudgetTests(unittest.TestCase):
    def test_units_do_not_change_a_tight_cap(self):
        I = torch.eye(2,dtype=torch.double)
        b = I[0]
        for scale in (1.e-15,1.,1.e15):
            u,mu = Budget(I,b,scale*I,scale*b/8.).solve()
            torch.testing.assert_close(u,.25*b,rtol=1.e-12,atol=1.e-12)
            self.assertAlmostEqual(mu*scale,6.,places=10)

    def test_shifted_ball_and_inactive_cap(self):
        I = torch.eye(2,dtype=torch.double)
        g = I.new_tensor([1.,0.])
        for b in (I.new_tensor([4.,4.]),g,torch.zeros_like(g)):
            # Project b onto the ball centered at g with radius one.
            u,mu = Budget(I,b,I,g).solve()
            scale = max(1.,float((b-g).norm()))
            torch.testing.assert_close(u,g+(b-g)/scale,atol=1.e-12,rtol=1.e-12)
            self.assertAlmostEqual(mu,scale-1.,places=11)

    def test_halfspace_metric_projection_and_repeated_add(self):
        H = torch.tensor([[3.,1.],[1.,2.]],dtype=torch.double)
        b = H.new_tensor([4.,3.])
        a = H.new_tensor([1.,2.])
        cap = H.new_tensor([.7])
        model = Budget(H,b,H*0.,b*0.)
        model.add(a[None],cap)
        model.add(torch.stack((-a,a*0)),H.new_tensor([1.,0.]))
        self.assertEqual(len(model.h),2)
        u,mu = model.solve()
        start,direction = [torch.linalg.solve(H,v) for v in (b,a)]
        expected = start-direction*((a@start-cap)/(a@direction))
        torch.testing.assert_close(u,expected,atol=1.e-8,rtol=1.e-8)
        self.assertEqual(mu,0.)

    def test_active_ellipsoid_and_cut_in_nondiagonal_metric(self):
        # Construct the linear term from known, strictly positive KKT multipliers.
        rng = torch.Generator().manual_seed(41)
        X,Y = torch.randn(2,6,4,dtype=torch.double,generator=rng)
        H,R = X.T@X,Y.T@Y
        target = H.new_tensor([.4,-.2,.8,.1])
        g = .5*(R@target)+H.new_tensor([.1,.2,0.,0.])
        a = H.new_tensor([1.,0.,1.,0.])
        b = H@target+.75*(R@target-g)+1.2*a
        model = Budget(H,b.reshape(2,2),R,g.reshape(2,2))
        model.add(torch.stack((a,-a)).reshape(2,2,2),H.new_tensor([a@target,.3]))
        u,mu = model.solve()
        torch.testing.assert_close(u,target.reshape(2,2),atol=1.e-7,rtol=1.e-7)
        self.assertAlmostEqual(mu,.75,places=6)
        self.assertAlmostEqual(float((.5*R@u.flatten()-g)@u.flatten()),0.,places=6)

    def test_dual_gradient_with_dependent_rows_and_singular_cap(self):
        rng = torch.Generator().manual_seed(9)
        X,Y = torch.randn(2,7,6,dtype=torch.double,generator=rng)
        model = Budget(X.T@X,X[0],Y[:3].T@Y[:3],Y[1])
        model.add(torch.stack((X[1],X[2],-2.*X[1])),X.new_tensor([1.,.1,.2]))
        lam = np.array([.4,.6,.9,.35])
        _,grad = model.dual(lam)
        eps = 1.e-6
        estimate = [(model.dual(lam+v)[0]-model.dual(lam-v)[0])/(2*eps)
                    for v in eps*np.eye(len(lam))]
        np.testing.assert_allclose(grad,estimate,rtol=1.e-7,atol=1.e-9)

    def test_invalid_metric_or_plane(self):
        I = torch.eye(2,dtype=torch.double)
        with self.assertRaises(ValueError):
            Budget(I,I[0],-I,I[1])
        model = Budget(I,I[0],I,I[1])
        for a,h in [(I[1],-.001),(I[1],np.inf),(I[0]*np.nan,.2)]:
            with self.assertRaises(ValueError):
                model.add(a[None],I.new_tensor([h]))


class PlaneTests(unittest.TestCase):
    def test_point_and_secant_cuts_match_nonlinear_autograd(self):
        rng = torch.Generator().manual_seed(3)
        def sample(*size):
            return torch.randn(*size,dtype=torch.double,generator=rng)
        A,B,C = sample(5,3),sample(5,4,2),sample(3,2)
        x = sample(5,4)*.01
        unit = .5
        old = sample(5,4)*.001
        def residual(coef):
            u = (B@(A@coef).unsqueeze(2)).squeeze(2)
            return u+.1*u.pow(3)+old
        u = (B@(A@C).unsqueeze(2)).squeeze(2)
        T = (1.+.3*u.square())[:,:,None]*B
        points,pairs = torch.tensor([1,3]),torch.tensor([[0,1],[2,4]])
        for ids,links in ((points,pairs),(points,pairs[:0]),(points[:0],pairs)):
            rows,upper = planes(A,T,x,residual(C),old,C,ids,links,unit)
            def norms(coef):
                r = residual(coef)
                v = [r[k] for k in ids]+[r[i]-r[j] for i,j in links]
                return torch.stack([q.norm() for q in v])
            J = torch.autograd.functional.jacobian(norms,C).flatten(1)
            torch.testing.assert_close(rows,J)
            bound = C.new_tensor([.05/unit]*len(ids)+[(x[i]-x[j]).norm() for i,j in links])
            base = norms(C*0.)
            self.assertTrue((base<bound).all())
            self.assertTrue((norms(C)>bound).all())
            # Evaluate the affine approximation at the supplied iterate.
            torch.testing.assert_close(upper+norms(C)-J@C.flatten(),.95*bound+.05*base)
            self.assertTrue((rows@C.flatten()>upper).all())

    def test_cuts_never_exclude_zero_when_linearization_is_infeasible(self):
        A = torch.ones((2,1),dtype=torch.double)
        x = A.new_tensor([[.01],[0.]])
        r = A.new_tensor([[3.],[-2.]])
        rows,bounds = planes(A,A[:,:,None],x,r,0.*r,A.new_zeros(1,1),
                             torch.tensor([0]),torch.tensor([[0,1]]),1.)
        torch.testing.assert_close(bounds,A.new_zeros(2))
        torch.testing.assert_close(rows,A.new_tensor([[1.],[0.]]))


if __name__=='__main__':
    unittest.main()
