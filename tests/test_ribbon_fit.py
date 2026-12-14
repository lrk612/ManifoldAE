"""Constrained row shrinkage, joint receiver pricing, and the inference-time gate."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import ribbon_fit as rf
    from reserve_budget import price
    from ribbon_limit import residual
    from ribbon_local import local


def real(a):
    return torch.tensor(a,dtype=torch.double)


class RibbonFitTests(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(631)

    def rand(self,*shape):
        return torch.rand(*shape,dtype=torch.double,generator=self.gen)

    def test_water_level_keeps_small_cancelling_and_distant_rows(self):
        # Positive load .02, .10, .16. Only the last two exceed the common cap.
        V = real([[.98,.88,.7],[.8,.3,.5],[.9,.1,-.5],
                  [.7,.7,.3],[-.95,-.7,.5],[1.,-1.,.3]])
        A = real([[.2,.2,.2,.2,.2,0.]])
        walls = A,torch.tensor([0]),torch.tensor([1]),real([1.]),real([1.]),real([.102])
        snapshot = V.clone()
        W,n = local(walls,V)
        self.assertEqual(n,1)
        torch.testing.assert_close(local(walls,V,rounds=1)[0],W)
        h = (.999*.102-.02)/2
        factors = real([1.,h/.1,h/.16,1.,1.,1.])
        torch.testing.assert_close(W,V*factors[:,None])
        torch.testing.assert_close(snapshot,V)
        # The slack is obeyed even after all negative contributors disappear.
        load = (A[0]*(W[:,0]-W[:,1])).relu().sum()
        self.assertAlmostEqual(float(load),.999*.102)

    def test_new_wall_uncovered_after_removing_negative_contribution(self):
        V = real([[1.,0.],[-1.,1.],[.25,-.75]])
        walls = (real([[1.,0.,0.],[.8,.2,0.]]),torch.tensor([0,1]),torch.tensor([1,0]),
                 real([1.,1.]),real([1.,1.]),real([0.,.1]))
        self.assertEqual((residual(walls,V)>0).tolist(),[True,False])
        W,n = local(walls,V)
        self.assertEqual(n,2)
        self.assertTrue((residual(walls,W)<=0.).all())
        torch.testing.assert_close(W,V*real([[0.],[.999*.1/.4],[1.]]))
        again,cycles = local(walls,W)
        self.assertEqual(cycles,0)
        torch.testing.assert_close(again,W)

    def test_random_walls_and_rowwise_direction(self):
        for K,n,m in [(2,7,29),(5,32,173),(8,57,420)]:
            V = 2.*self.rand(n,K)-1.
            j = torch.arange(m)%K
            k = (j+1+torch.arange(m)//K%(K-1))%K
            A = self.rand(m,n).softmax(1)
            p,q = 1.5*self.rand(m),1.5*self.rand(m)
            b = .08*self.rand(m)
            walls = A,j,k,p,q,b
            self.assertTrue((residual(walls,V)>0.).any())
            W,_ = local(walls,V)
            # Check each inequality directly without using the helper under test.
            lhs = (A*(p[:,None]*W.T[j]-q[:,None]*W.T[k])).sum(1)
            self.assertTrue((lhs<=b+1.e-12).all())
            ratio = (W*V).sum(1)/V.square().sum(1)
            self.assertTrue(((ratio>=0.)&(ratio<=1.+1.e-14)).all())
            torch.testing.assert_close(W,ratio[:,None]*V)
            self.assertTrue(W.any())

    def test_empty_and_invalid_local_inputs(self):
        V = real([[1.,-.2]])
        empty = (V.new_empty(0,1),torch.empty(0,dtype=torch.long),torch.empty(0,dtype=torch.long),
                 real([]),real([]),real([]))
        W,n = local(empty,V)
        self.assertEqual(n,0)
        torch.testing.assert_close(W,V)
        for u in (V*1.01,V*torch.nan):
            with self.assertRaises(ValueError):
                local(empty,u)
        bad = (real([[1.]]),torch.tensor([0]),torch.tensor([1]),real([1.]),real([1.]),real([-.1]))
        with self.assertRaises(ValueError):
            local(bad,V)

    def test_zero_slack_matches_independent_budget_oracle(self):
        for K in (2,4,23):
            s = 12.*self.rand(125,2,K)-6.
            e = .1*self.rand(*s.shape)
            k = torch.arange(len(s))%K
            e[0] = .05
            e[1,0] = .051
            e[2] = .08
            e[2,:,k[2]] = 0.
            expected = price(s,e,k)
            self.assertTrue(torch.isfinite(expected[0]))
            self.assertTrue(torch.isinf(expected[1:3]).all())
            exact = rf.cost(s,k,e,slack=0.)
            torch.testing.assert_close(exact,expected)
            torch.testing.assert_close(rf.cost(s.flip(1),k,e.flip(1),slack=0.),exact)
            buffered = rf.cost(s,k,e)
            self.assertTrue(((exact<=buffered)&(buffered<=exact+.04+1.e-12)).all())

    def test_cost_backpropagates_for_double_owner_and_prices_other_side(self):
        k = torch.tensor([0])
        s = real([[[2.,1.],[4.,0.]]]).requires_grad_()
        e = torch.zeros_like(s)
        value = rf.cost(s,k,e)
        torch.testing.assert_close(value,real([1.54]))
        g, = torch.autograd.grad(value.sum(),s)
        torch.testing.assert_close(g,real([[[1.,-1.],[0.,0.]]]))
        # The second endpoint cannot use the winning expert. Its error now dominates.
        e[0,1,0] = .06
        torch.testing.assert_close(rf.cost(s,k,e),real([4.]))

    def test_kernel_and_gain_bound_the_composed_scores(self):
        x,c,w = self.rand(96,3),self.rand(15,3),.1+self.rand(15)
        A = rf.kernel(x,c,w)
        phi = torch.exp(-.5*((x[:,None]-c)/w[None,:,None]).square().sum(2))
        torch.testing.assert_close(A,phi/(.25+phi.sum(1,keepdim=True)))
        self.assertTrue((A>=0.).all() and (A.sum(1)<1.).all())
        ref = self.rand(12,8,6)
        old = ref+8.*self.rand(*ref.shape)-4.
        old[0,0] = ref[0,0]+real([-4.,4.,0.,0.,-4.,4.])
        gain = rf.gain(old,ref)
        torch.testing.assert_close(gain[0,0],real([0.,0.,1.5,1.5,0.,0.]))
        state = A,old,gain
        V = 2.*self.rand(15,6)-1.
        torch.testing.assert_close(rf.apply(state,torch.zeros_like(V)),old)
        for coeff in (V,torch.ones_like(V),-torch.ones_like(V)):
            self.assertTrue(((rf.apply(state,coeff)-ref).abs()<=4.+1.e-12).all())

    def test_gate_matches_design_at_clean_time_and_damps_noisy_increment(self):
        h = real([[1.,-2.,9.,.2,.1,.99],[1.,-2.,-7.,.2,.1,.1]])
        c,w,V = real([[.2,.1]]),real([.4]),real([[1.,-1.]])
        raw = lambda t:t[:,:2]
        old = lambda t:1.6*t[:,:2]
        gate = rf.Gate(old,raw,c,w,V)
        current = old(h)
        clean = rf.apply((rf.kernel(h[:,-3:-1],c,w),current,rf.gain(current,raw(h))),V)
        v = .4**2/2.
        alpha = (v+(.01/.99)**2)/(v+9.**2)
        torch.testing.assert_close(gate(h),current+real([[1.],[alpha]])*(clean-current))
        torch.testing.assert_close(rf.Gate(old,raw,c,w,torch.zeros_like(V))(h),current)
        torch.testing.assert_close(rf.Gate(old,raw,c[:0],w[:0],V[:0])(h),current)

    def test_gate_jvp_includes_gain_kernel_and_time(self):
        h = real([[.3,.8,-.1,.45],[.4,-.8,.3,.76]])
        v = real([[-.2,.6,.4,.1],[.1,-.3,.7,-.3]])
        gate = rf.Gate(lambda u:1.7*u[:,:2],lambda u:u[:,:2],real([[.1],[.4]]),
                       real([.3,.4]),real([[.8,-.9],[-.2,.1]]))
        y,j = torch.func.jvp(gate,(h,),(v,))
        torch.testing.assert_close(y,gate(h))
        finite = (gate(h+1.e-6*v)-gate(h-1.e-6*v))/(2.e-6)
        torch.testing.assert_close(j,finite,rtol=1.e-6,atol=1.e-8)

    def test_attach_rejects_bad_coefficients_and_widths(self):
        net = nn.Linear(1,2).double()
        net.moe = nn.Module()
        net.moe.n_experts = 2
        net.moe.gate = nn.Identity()
        c,w,V = real([[0.]]),real([1.]),real([[1.,-1.]])
        for state in ((c,w,V*1.01),(c,w*0,V),(c,w,V*torch.nan),(c,w,V[:,:1])):
            with self.assertRaises(ValueError):
                rf.attach(net,net,state)


if __name__=='__main__':
    unittest.main()
