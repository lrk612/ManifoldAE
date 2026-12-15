"""Verify the training-only gate regression against its actual quadratic objective."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from drift_learn import design,regress


class DriftLearn(unittest.TestCase):
    def test_unrecoverable_parent_exits_leave_gate_unchanged(self):
        torch.manual_seed(7)
        x = torch.randn(30,4,dtype=torch.double)
        t = torch.randn(5,dtype=x.dtype)
        for room in [x.new_empty(0),x.new_tensor([0.,-.7])]:
            a,b,row = regress(t,x,x[:3],x[:1],x[:len(room)],room)
            torch.testing.assert_close(a,t)
            self.assertAlmostEqual(b,1.)
            self.assertEqual((row['eligible'],row['linear_risk']),(0,0.))

    def test_full_solution_minimizes_loss_beyond_scaling(self):
        torch.manual_seed(495)
        x = torch.randn(60,5,dtype=torch.double)
        t = torch.randn(6,dtype=x.dtype)
        roots,ties,y = x[:24],x[24:36],x[36:]
        room = x.new_tensor([.05,.4,.01,-.1]*6)
        v,alpha,r = regress(t,x,roots,ties,y,room)
        self.assertEqual(r['eligible'],18)
        def anchors(h):
            a = design(h)
            return a/(.5+(a@t).abs())[:,None]
        mats = [anchors(x),anchors(roots),2*design(ties)]
        ridge = .001*sum(a.square().mean() for a in mats)
        valid = room>0
        def loss(u):
            pred = design(y[valid])@u/room[valid].clamp_min(.05)
            return (sum((a@(u-t)).square().mean() for a in mats)
                    +ridge*(u-t).square().sum()+pred.square().mean())
        p = v.clone().requires_grad_()
        g, = torch.autograd.grad(loss(p),p)
        self.assertLess(float(g.norm()),1.e-9)
        a = t.new_tensor(alpha,requires_grad=True)
        g, = torch.autograd.grad(loss(t*a),a)
        self.assertLess(float(g.abs()),1.e-9)
        self.assertLess(float(loss(v)),float(loss(t*alpha)))
        self.assertLess(float(loss(t*alpha)),float(loss(t)))


if __name__=='__main__':
    unittest.main()
