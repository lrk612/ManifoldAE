"""Check signed pair penalties, exact counts, and fixed-graph updates."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import sector_train as train
    from sector_audit import audit
    from sector_rescue import alternatives
    from pilot import MoE_BottleneckNet, smooth
    from cross_derivative import feature


class TestSectorTrain(unittest.TestCase):
    def test_alternatives_distinguish_coverage_from_separation(self):
        errors = torch.tensor([[[.02,.2],[.3,.03]],[[.01,.2],[.04,.2]],
                               [[.09,.5],[.06,.07]],[[.08,.12],[.3,.01]]])
        allowed = torch.ones_like(errors,dtype=torch.bool)
        allowed[0,1,1] = False
        r = alternatives(errors,allowed,0)
        self.assertEqual(r['own'].tolist(),[False,True,False,False])
        self.assertEqual(r['distinct'].tolist(),[True,False,False,False])
        self.assertFalse(r['band'].any())
        self.assertEqual(r['missing'].tolist(),[False,False,True,True])
        self.assertEqual(r['missing_both'].tolist(),[False,False,True,False])
        self.assertEqual(r['only_same'].tolist(),[False,True,False,False])

    def test_computed_penalty_matches_matrix_mining(self):
        torch.manual_seed(15)
        x,y = torch.randn(2,16,3,dtype=torch.double)
        q,r,c = train.matrices(x,y)
        d = x[:,None]-x
        e = (y-x)[:,None]-(y-x)
        torch.testing.assert_close(q,d.square().sum(2))
        torch.testing.assert_close(r,e.square().sum(2))
        torch.testing.assert_close(c,(d*e).sum(2))
        pairs = torch.cartesian_prod(torch.arange(16),torch.arange(16))
        for arm in ('signed','bound'):
            pick = train.hardest(q,r,c,1.,arm)
            losses = train.penalties(x[pairs],y[pairs],1.,arm).reshape(16,16)
            torch.testing.assert_close(losses[torch.arange(16),pick],losses.amax(1))
            self.assertTrue((torch.arange(16)!=pick).all())

    def test_rotation_is_injective_without_monotonicity(self):
        x = torch.tensor([[0.,0.],[0.,1.],[1.,0.],[1.,1.]])
        r = audit(x,-x,1.,block=1)
        self.assertEqual(r['flip'],6)
        self.assertEqual(r['min_slope'],-1.)
        self.assertEqual(r['max_rho'],2.)
        y = x+torch.tensor([10.,-5.])
        self.assertEqual(audit(x,y,1.)['rho_bad'],0)

    def test_strong_monotonicity_does_not_need_residual_contraction(self):
        x = torch.tensor([[0.,0.],[1.,0.],[1.,0.],[0.,1.]])
        r = audit(x,3*x,1.,2)
        self.assertEqual(r['pairs'],5)
        self.assertEqual(r['rho_bad'],5)
        self.assertEqual(r['below'],0)
        self.assertEqual(r['min_slope'],3.)
        self.assertEqual(audit(x,3*x,1.,7),r)

    def test_gradient_and_scale(self):
        x = torch.tensor([[[1.,0.],[2.,-1.]],[[0.,0.],[0.,0.]]])
        y = torch.zeros_like(x,requires_grad=True)
        for arm in ('bound','signed'):
            penalty = train.penalties(x,y,1.,arm)
            self.assertTrue(torch.isfinite(penalty).all())
            torch.testing.assert_close(penalty,torch.tensor([.25,0.]))
            torch.testing.assert_close(penalty,train.penalties(6*x,6*y,36.,arm))
            grad, = torch.autograd.grad(penalty.sum(),y)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertLess(float(train.penalties(x,y-.1*grad,1.,arm).sum()),.25)

    def test_fixed_buffer_and_gate(self):
        torch.manual_seed(2)
        net = smooth(MoE_BottleneckNet(64,intrinsic_dim=2,n_experts=3),6.).eval()
        x = torch.randn(36,64)
        net.requires_grad_(False)
        h = feature(net,x)
        idx = torch.arange(36)
        k = idx%3
        scale = x.square().sum(1).mean()
        scores = net.moe.gate(h)
        for mode in train.PAIRS:
            rng = torch.random.get_rng_state()
            guard = train.PairGuard(net,x,h,idx,k,scale,11,mode)
            ptr = guard.partner.data_ptr()
            guard.refresh(.5)
            self.assertEqual(ptr,guard.partner.data_ptr())
            self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
            self.assertTrue(torch.equal(k,k[guard.partner]))
            self.assertFalse((idx==guard.partner).any())
            self.assertTrue(torch.isfinite(guard.loss(net,h,idx)))
        torch.testing.assert_close(scores,net.moe.gate(h),rtol=0,atol=0)
