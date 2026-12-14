"""Check chart regression against explicit least squares and feasibility limits."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from chart_guard import guard,system


class ChartGuardTests(unittest.TestCase):
    def test_empty_core_or_basis(self):
        for n,p in [(0,0),(0,2),(3,0)]:
            x = torch.zeros(n,2,dtype=torch.double)
            A = x.new_zeros(n,p)
            H = x.new_ones(p,2)
            W,alpha = guard(x,A,x,torch.eye(p,dtype=x.dtype),H,1.)
            self.assertEqual(alpha,0.)
            torch.testing.assert_close(W,torch.zeros_like(H))

    def test_nonfinite_guard_input(self):
        for value in (float('nan'),float('inf')):
            for i in range(5):
                args = [torch.eye(2,dtype=torch.double) for _ in range(5)]
                args[i][0,0] = value
                with self.assertRaises(ValueError):
                    guard(*args,1.)

    def test_full_weighted_system(self):
        rng = torch.Generator().manual_seed(37)
        def draw(n):
            return (torch.randn(n,4,dtype=torch.double,generator=rng),
                    torch.randn(n,2,dtype=torch.double,generator=rng),
                    torch.rand(n,dtype=torch.double,generator=rng))
        value = draw(7)
        jets = [draw(7),draw(7)]
        jets[1][2][0] = 0.
        for terms in ([],jets):
            G,H = system(*value,terms)
            # Stack independent value and derivative rows, including the ridge.
            rows = [value,*terms]
            A = torch.cat([w.sqrt()[:,None]*a for a,r,w in rows])
            Y = torch.cat([-w.sqrt()[:,None]*r for a,r,w in rows])
            ridge = .01*A.square().sum(0).mean()
            A = torch.cat((A,ridge.sqrt()*torch.eye(4,dtype=A.dtype)))
            Y = torch.cat((Y,Y.new_zeros(4,2)))
            torch.testing.assert_close(G,A.T@A)
            torch.testing.assert_close(H,A.T@Y)
            torch.testing.assert_close(torch.linalg.solve(G,H),torch.linalg.lstsq(A,Y).solution)

    def test_point_limit_and_zero_distance_pairs(self):
        # Coincident inputs contribute point constraints only.
        x = torch.tensor([[0.,0.],[0.,0.],[1.,0.]],dtype=torch.double)
        A = torch.eye(3,dtype=x.dtype)
        r = torch.zeros_like(x)
        proposal = x.new_tensor([[.03,.04],[-.03,0.],[0.,0.]])
        W,alpha = guard(x,A,r,A,proposal,1.,rounds=0)
        self.assertAlmostEqual(alpha,.999*.0499/.05)
        torch.testing.assert_close(W,alpha*proposal)
        # A feasible move at the duplicate must not be suppressed by its pair.
        W,alpha = guard(x,A,r,A,proposal*.5,1.)
        self.assertEqual(alpha,1.)
        torch.testing.assert_close(W,proposal*.5)

    def test_secant_can_limit_a_pointwise_feasible_step(self):
        x = torch.tensor([[0.],[.02],[1.]],dtype=torch.double)
        A = torch.eye(3,dtype=x.dtype)
        r = x.new_tensor([[.008],[-.008],[0.]])
        proposal = x.new_tensor([[.02],[-.02],[0.]])
        W,alpha = guard(x,A,r,A,proposal,1.,rounds=0)
        # Initial slope is 0.8 and the proposed increment has slope 2.
        self.assertAlmostEqual(alpha,.999*(.97+.03*.8-.8)/2.)
        torch.testing.assert_close(W,proposal*alpha)
        # Penalized refits must respect the same bounds in other observation units.
        ref,fraction = guard(x,A,r,A,proposal,1.)
        self.assertGreater(float(ref.norm()),0.)
        for c in (.125,8.):
            W,alpha = guard(c*x,A,c*r,A,c*proposal,c)
            self.assertAlmostEqual(alpha,fraction)
            torch.testing.assert_close(W,c*ref)
            y = c*r+A@W
            self.assertLessEqual(float(y.norm(dim=1).max()),.0499*c)
            self.assertLessEqual(float((y[0]-y[1]).norm()),(.97+.03*.8)*.02*c)

    def test_imperfect_start_keeps_only_nonworsening_changes(self):
        x = torch.tensor([[0.],[1.]],dtype=torch.double)
        A = torch.eye(2,dtype=x.dtype)
        r = x.new_tensor([[.125],[0.]])
        # A point already beyond the nominal limit permits no outward step.
        W,alpha = guard(x,A,r,A,r,1.,rounds=0)
        self.assertEqual(alpha,0.)
        torch.testing.assert_close(W,torch.zeros_like(r))
        # A path through zero may reach the opposite side of the ball.
        W,alpha = guard(x,A,r,A,-4*r,1.,rounds=0)
        self.assertAlmostEqual(alpha,.999*.5)
        self.assertLess(float((r+W).norm()),float(r.norm()))
        # Both points pass individually, but the original secant is already too long.
        r = x.new_tensor([[.015],[-.015]])
        W,alpha = guard(.02*x,A,r,A,r,1.,rounds=0)
        self.assertAlmostEqual(alpha,0.)
        torch.testing.assert_close(W,torch.zeros_like(r))

    def test_refit_with_both_point_and_pair_violations(self):
        x = torch.tensor([[0.],[.02],[1.]],dtype=torch.double)
        A = torch.eye(3,dtype=x.dtype)
        proposal = x.new_tensor([[.06],[-.06],[.08]])
        W,alpha = guard(x,A,torch.zeros_like(x),A,proposal,1.,rounds=1)
        # The short edge appears in both directions, plus three point rows.
        edge = (A[0]-A[1])/.02
        extra = torch.cat((torch.stack([edge,-edge]),A))
        target = x.new_tensor([[.94],[-.94],[.047],[-.047],[.047]])
        s = .03*(3/5)**.5
        fit = torch.linalg.lstsq(torch.cat((A,s*extra)),torch.cat((proposal,s*target))).solution
        nearest = .97*.02/float((fit[0]-fit[1]).norm())
        cap = .0499/float(fit.abs().max())
        self.assertAlmostEqual(alpha,.999*min(nearest,cap))
        torch.testing.assert_close(W,alpha*fit)
