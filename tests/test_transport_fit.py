"""Ordered overlap paths, transported derivatives and one-sided support corrections."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from transport_fit import cloud,pairs,transport
    from support_fit import arc,correct,dual,sites


def linear_gate():
    base = SimpleNamespace(enc=lambda x,s:x,radius=1.,axes=torch.ones(1,1,dtype=torch.double))
    moe = SimpleNamespace(gate=lambda x:torch.cat((torch.zeros_like(x),x),1))
    return SimpleNamespace(autoencoder=base,moe=moe)


class TransportTests(unittest.TestCase):
    def test_ordered_sources_including_triple(self):
        # Distinguish the full training rows from those inside the candidate set.
        scores = torch.tensor([[0.,-1.,-9.],[-1.,0.,-.2],[.2,0.,-.1]],dtype=torch.double)
        net = linear_gate()
        net.moe.gate = lambda h:scores
        net.moe.experts = [lambda h,k=k:(h+k,h) for k in range(3)]
        x = scores.new_tensor([[10.],[20.],[30.]])
        r = scores.new_tensor([1.,2.,3.])
        use = scores.amax(1,keepdim=True)-scores<.5
        src,dest = pairs(use)
        self.assertEqual(src.tolist(),[1,2,3,3,4,4,5,5])
        self.assertEqual(dest.tolist(),[2,1,1,2,0,2,0,1])
        _,_,(a,da,j,radius) = cloud(net,x,x.new_ones(3,1,1),r,x.new_ones(1,1))
        self.assertEqual(a[:,-2].tolist(),[21.,22.,30.,30.,31.,31.,32.,32.])
        self.assertEqual(radius.tolist(),[2.,2.,3.,3.,3.,3.,3.,3.])
        torch.testing.assert_close(j,dest)
        self.assertTrue((da[:,:,2]==1).all())

    def test_nonlinear_landing_point_and_propagated_tangent(self):
        net = linear_gate()
        net.autoencoder.enc = lambda x,s:x.square()+s
        net.autoencoder.axes *= .8
        net.moe.experts = [lambda h:(h,h),lambda h:(-2*h,h)]
        rng = torch.Generator().manual_seed(7)
        def rand(*shape):
            return torch.randn(*shape,generator=rng,dtype=torch.double)
        a,b,w,omega = rand(131,4),rand(131,2,4),rand(4,1),rand(1,1)
        r = rand(len(a)).abs()
        j = torch.arange(len(a))%2
        actual = transport(net,omega,w,a,b,j,r)
        # Differentiate the entire composed map by hand, including the PCA round trip.
        y = .64*(a@w)
        sign = (1.-3.*j[:,None])
        f = sign*(y.square()+.01/.99)
        t = f@omega
        diff = torch.cat((t.sin(),t.cos(),f,torch.ones_like(f)),1)-a
        expected = diff.T@diff
        for v in b.unbind(1):
            df = sign*2*y*(.64*(v@w))
            dt = df@omega
            dv = torch.cat((t.cos()*dt,-t.sin()*dt,df,torch.zeros_like(df)),1)-v
            expected += dv.T@(dv*r[:,None].square()/32.)
        torch.testing.assert_close(actual,expected,rtol=1.e-10,atol=1.e-10)

    def test_absent_overlap_is_no_op(self):
        net = linear_gate()
        x = torch.linspace(1.,2.,16,dtype=torch.double)[:,None]
        y,k,j,n = sites(net,x,x.new_ones(16,1,1),x.new_ones(16))
        self.assertEqual((len(y),len(k),len(j),n),(0,0,0,0))
        w = x.new_ones(4,1)
        a = x.new_empty(0,4)
        matrix = transport(net,w,w,a,a[:,None],j,x.new_empty(0))
        torch.testing.assert_close(matrix,x.new_zeros(4,4))
        chol = torch.eye(4,dtype=x.dtype)
        torch.testing.assert_close(correct(net,chol,w,a,j,x.new_empty(0),1.),w)

    def test_arc_endpoints_and_tangents(self):
        a = torch.tensor([[0.,1.]],dtype=torch.double)
        b = a.new_tensor([[3.,-1.]])
        u,v = torch.eye(2,dtype=a.dtype).reshape(2,1,2,1)
        for t,x,velocity in [(0.,a,[3.,0.]),(1.,b,[0.,-2.])]:
            q = a.new_tensor([[t]])
            y,dy = torch.func.jvp(lambda s:arc(a,b,u,v,s),(q,),(torch.ones_like(q),))
            torch.testing.assert_close(x,y)
            torch.testing.assert_close(dy,a.new_tensor([velocity]))

    def test_boundary_probes_are_on_the_interior_side(self):
        net = linear_gate()
        x = torch.linspace(-1.,1.,17,dtype=torch.double)[:,None]
        y,k,j,n = sites(net,x,x.new_ones(17,1,1),x.new_ones(17))
        self.assertGreater(n,0)
        self.assertTrue((k!=j).all())
        self.assertTrue((y.abs()<.5).all())
        self.assertAlmostEqual(float(y.min()),-.5,delta=1.e-5)
        self.assertAlmostEqual(float(y.max()),.5,delta=1.e-5)

    def test_dual_satisfies_primal_stationarity(self):
        # The second constraint has slack at the optimum and contributes no force.
        g = torch.tensor([[2.,.4],[.4,1.5]],dtype=torch.double)
        a = g.new_tensor([[1.,.2],[1.,.2],[.3,1.]])
        normals = g.new_tensor([[1.,0.],[1.,0.],[.6,.8]])
        need = g.new_tensor([1.,.1,.7])
        step = dual(torch.linalg.cholesky(g),a,normals,need,2.)
        violation = need-((a@step)*normals).sum(1)
        self.assertEqual((violation>0).tolist(),[True,False,True])
        force = 2.*violation.clamp_min(0.)
        torch.testing.assert_close(g@step,a.T@(force[:,None]*normals),rtol=1.e-7,atol=1.e-8)

    @torch.no_grad()
    def test_margin_update_only_changes_the_violating_row(self):
        net = linear_gate()
        a = torch.eye(2,dtype=torch.double)
        w = a.new_tensor([[-.8],[.1]])
        j = torch.ones(2,dtype=torch.long)
        # At -.8 the initial margin is -.3, so a unit penalty moves halfway to .1.
        out = correct(net,a,w,a,j,a.new_full((2,),.1),1.,steps=1)
        torch.testing.assert_close(out,a.new_tensor([[-.6],[.1]]))
