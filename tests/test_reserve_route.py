"""Fixed-budget gate moves and joint side/receiver decisions on synthetic arcs."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import reserve_route as route


def real(a):
    return torch.tensor(a,dtype=torch.double)


class ReserveRouteTests(unittest.TestCase):
    def test_move_preserves_composed_budget_and_has_slope_at_zero(self):
        a = real([-3.,-.2,0.,.4,2.])
        previous = 4.*a.tanh()
        value = real([2.,1.,0.,-1.,-2.])
        target = 4.*torch.tanh(a+torch.atanh(.999*value.tanh()))
        torch.testing.assert_close(previous+route.move(previous,value),target)
        v = torch.zeros_like(a,requires_grad=True)
        m = route.move(previous,v)
        torch.testing.assert_close(m,torch.zeros_like(m))
        g, = torch.autograd.grad(m.sum(),v)
        torch.testing.assert_close(g,4.*.999*(1.-(previous/4.).square()))

    def test_saturated_offsets_and_opposite_extremes(self):
        for dtype in (torch.float32,torch.float64):
            offsets = torch.linspace(-4.,4.,33,dtype=dtype)[:,None]
            values = offsets.new_tensor([[-1.e5,-1.,0.,1.,1.e5]])
            y = offsets+route.move(offsets,values)
            self.assertTrue(torch.isfinite(y).all())
            self.assertLessEqual(float(y.abs().max()),4.+2.e-6)
            self.assertTrue((y.diff(dim=1)>=0.).all())
            torch.testing.assert_close(y[[0,-1]],offsets[[0,-1]].expand(2,5))

    def test_eligibility_excludes_source_checks_both_score_limits_and_all_errors(self):
        k = torch.tensor([0])
        s = real([[[[0.,-7.48,-7.47,0.]], [[-1.,-7.6,0.,-8.]]]]).repeat(1,1,2,1)
        err = torch.full_like(s,.05)
        err[0,1,1,2] = .05001
        # Side zero tests the .52 exit gap. Side one tests a different top scorer.
        eligible = route.eligibility(k,err,s)
        self.assertEqual(eligible.tolist(),[[[False,False,True,True],[False,True,False,False]]])
        torch.testing.assert_close(eligible,route.eligibility(k,err,s+2.))

    def test_cannot_mix_accurate_experts_on_one_arc(self):
        s = real([[[[3.,2.,1.],[1.,2.,3.]],[[3.,2.,1.],[1.,2.,3.]]]])
        k = torch.tensor([1])
        err = torch.zeros_like(s)
        err[:,:,:,0] = real([0.,.1])
        err[:,:,:,2] = real([.1,0.])
        self.assertTrue(route.eligibility(k,err[:,:,:1],s[:,:,:1]).any())
        self.assertTrue(route.eligibility(k,err[:,:,1:],s[:,:,1:]).any())
        allowed = route.eligibility(k,err,s)
        self.assertFalse(allowed.any())
        self.assertTrue(torch.isinf(route.transfer(s,k,allowed).values).all())
        # Even when both receivers can reconstruct all points, neither wins throughout.
        all_ok = route.eligibility(k,torch.zeros_like(s),s)
        cost = route.transfer(s,k,all_ok).values
        torch.testing.assert_close(cost,real([1.52**2+2.**2]))

    def test_both_top1_source_scores_have_a_way_to_exit(self):
        s = real([[[[3.,1.,2.]],[[2.,1.5,1.]]]]).requires_grad_()
        k = torch.tensor([0])
        mask = route.eligibility(k,torch.zeros_like(s),s)
        cost,best = route.transfer(s,k,mask)
        self.assertEqual(best.item(),4)  # second side, expert one
        torch.testing.assert_close(cost,real([1.02**2+.5**2]))
        grad, = torch.autograd.grad(cost.sum(),s)
        # A descent step must lower the source and raise the selected receiver.
        torch.testing.assert_close(grad,real([[[[0.,0.,0.]],[[3.04,-3.04,0.]]]]))
        self.assertLess(float(route.transfer(s.detach()-.05*grad,k,mask).values),cost.item())
        swapped = route.transfer(s.detach().flip(1),k,mask.flip(1))
        self.assertEqual(swapped.indices.item(),1)
        torch.testing.assert_close(swapped.values,cost.detach())

    def test_exit_and_ownership_can_have_different_worst_sites(self):
        k = torch.tensor([0])
        s = real([[[[1.,0.,-1.],[-2.,0.,3.]], [[0.,2.,1.],[0.,2.,1.]]]])
        mask = torch.zeros(1,2,3,dtype=torch.bool)
        mask[0,0,1] = True
        cost,idx = route.transfer(s,k,mask)
        self.assertEqual(idx.item(),1)
        torch.testing.assert_close(cost,real([1.52**2+3.**2]))
        mask[0,1,1] = True
        cost,idx = route.transfer(s,k,mask)
        self.assertEqual(idx.item(),4)
        self.assertEqual(cost.item(),0.)

    def test_gate_applies_reliability_to_increment_only(self):
        h = real([[1.,-1.,9.,.2,.99],[1.,-1.,-8.,.2,.1]])
        c,w,coef = real([[.2]]),real([.3]),real([[.8,-2.]])
        ref = lambda v:v[:,:2]
        old = lambda v:ref(v)+v.new_tensor([-3.,3.5])
        gate = route.Gate(old,ref,c,w,coef)
        reliability = (.3**2+(.01/.99)**2)/(.3**2+9.**2)
        expected = old(h)+real([[1.],[reliability]])*route.move(old(h)-ref(h),coef)
        torch.testing.assert_close(gate(h),expected)
        torch.testing.assert_close(route.Gate(old,ref,c[:0],w[:0],coef[:0])(h),old(h))
        self.assertTrue(((expected-ref(h)).abs()<=4.).all())

    def test_gate_jvp_observation_time_and_original_scores(self):
        h = real([[.7,-.5,.8,.3],[-.3,.6,1.,.6]])
        v = real([[1.,.2,.3,.5],[-.4,.1,-.2,.3]])
        gate = route.Gate(lambda u:1.5*u[:,:2],lambda u:u[:,:2],
                          real([[.4],[.7]]),real([.2,.45]),real([[.45,-.22],[.1,.6]]))
        y,j = torch.func.jvp(gate,(h,),(v,))
        torch.testing.assert_close(y,gate(h))
        numeric = (gate(h+1.e-6*v)-gate(h-1.e-6*v))/(2.e-6)
        torch.testing.assert_close(j,numeric,rtol=1.e-6,atol=1.e-8)

    def test_basis_uses_unique_midpoints_on_both_sides(self):
        p = torch.zeros(2,2,6,1,dtype=torch.double)
        p[:,:,3,0] = real([[1.,2.],[3.,1.]])
        x = torch.ones(20,1,dtype=torch.double)
        c,w = route.basis(p,x)
        self.assertEqual(sorted(c[:,0].tolist()),[1.,2.,3.])
        torch.testing.assert_close(w,(c[:,0]-1.).abs().clamp_min(1.e-8))
        a,b = route.basis(p.flip(1),x,limit=2)
        torch.testing.assert_close(a,c[:2])
        torch.testing.assert_close(b,w[:2])

    def test_attach_validates_state_and_preserves_start(self):
        net = nn.Linear(1,2).double()
        net.moe = nn.Module()
        net.moe.n_experts = 2
        net.moe.gate = nn.Identity()
        c,w,coef = real([[0.]]),real([.1]),real([[1.,-2.]])
        gate = route.attach(net,net,(c,w,coef)).moe.gate
        self.assertIsInstance(gate,route.Gate)
        self.assertIsInstance(net.moe.gate,nn.Identity)
        for state in [(c,-w,coef),(c,w,coef[:,:1]),(c,w,coef*torch.inf),(c,w[:0],coef)]:
            with self.assertRaises(ValueError):
                route.attach(net,net,state)


if __name__=='__main__':
    unittest.main()
