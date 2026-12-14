"""Check the orientation repair and noise-dependent feature blend on CPU."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from domain_frame import Endpoint,adjust,signs
    from domain_sign import reversed_edges
    from domain_ring import patches,probe_points,derivative
    from domain_noise import projector,Project
    from domain_bound import Bounded
    from core.model import ExpertAE
    from pilot import smooth


class DomainFrameTests(unittest.TestCase):
    def test_increment_limit_and_join(self):
        from torch import nn
        parent = nn.Linear(2,2,bias=False,dtype=torch.double)
        updated = nn.Linear(2,2,bias=False,dtype=torch.double)
        with torch.no_grad():
            updated.weight.copy_(parent.weight+torch.eye(2))
        block = Bounded(nn.Sequential(nn.Identity(),nn.Identity(),updated),parent,.5)
        x = torch.tensor([[.3,.0],[.5,.0],[3.,4.]],dtype=torch.double)
        v = torch.ones_like(x)
        y,dy = torch.func.jvp(block,(x,),(v,))
        torch.testing.assert_close(y[:2],updated(x[:2]))
        torch.testing.assert_close(dy[:2],updated(v[:2]))
        self.assertLess(float((y[-1]-parent(x[-1])).norm()),1.)

    def test_span_and_regularization(self):
        x = torch.tensor([[1.,0.,-1.],[0.,1.,1.],[-1.,-1.,0.]],dtype=torch.double)
        mat,d = projector(x)
        self.assertEqual(d,2)
        torch.testing.assert_close(mat@mat,mat)
        model = Project(lambda u,s:u,mat)
        torch.testing.assert_close(model(x+x.new_tensor([1.,-1.,1.]),None),x)
        # Ridge limits the change in an underconstrained direction.
        design = np.zeros((4,2))
        tangent = np.array([[[1.,0.]],[[0.,.01]]])
        w = np.array([[1.],[-1.]])
        a,_ = adjust(design,tangent,w,np.ones(2),.5)
        b,_ = adjust(design,tangent,w,np.ones(2),.5,ridge=.02)
        self.assertLess(np.linalg.norm(b-w),np.linalg.norm(a-w))

    def test_quadratic_interpolation_and_oriented_tangents(self):
        a = np.random.default_rng(105).normal(size=(80,2))
        x = np.column_stack([a,a[:,0]**2+.3*a[:,0]*a[:,1]])
        frame = np.broadcast_to(np.eye(3)[:2],(len(a),2,3))
        rad,coef = patches(x,frame)
        p,b = probe_points(x,frame,rad,coef)
        u,v,h = np.moveaxis(p,-1,0)
        np.testing.assert_allclose(h,u*u+.3*u*v,atol=1.e-10)
        normal = np.stack((2*u+.3*v,.3*u,-np.ones_like(u)),-1)
        np.testing.assert_allclose(b@normal[...,None],0.,atol=1.e-10)
        self.assertTrue(np.all(np.linalg.det(b[...,:2])>0))
        np.testing.assert_allclose(b@b.swapaxes(-1,-2),np.broadcast_to(np.eye(2),b.shape[:-1]+(2,)),atol=1.e-10)

    def test_coordinate_derivative_in_observation_units(self):
        e = smooth(ExpertAE(64,2),6.).double()
        x = torch.randn(3,4,64,dtype=torch.double)
        b = torch.randn(3,4,2,64,dtype=torch.double)
        with torch.no_grad():
            jac = derivative(e,x.numpy(),b.numpy())@e.encoder[-1].weight.T.numpy()
        expected = torch.stack([torch.func.jvp(lambda a:e.encoder(8*a),(x,),(v,))[1]
                                for v in b.unbind(2)],dim=2)
        np.testing.assert_allclose(jac,expected.detach().numpy(),atol=1.e-7)

    def test_reversed_edges_ignore_local_basis_flips(self):
        edges = np.array([[0,1],[1,2],[2,3]])
        inside = np.array([True,True,True,False])
        basis = np.tile(np.eye(3,2),(4,1,1))
        jac = np.tile(np.eye(2),(4,1,1))
        jac[2,1,1] = -1.
        for reflected in ([],[1],[0,2]):
            change = np.tile(np.eye(2),(4,1,1))
            change[reflected,0,0] = -1.
            a,b,n,uncertain = reversed_edges(basis@change,edges,change@jac,inside)
            self.assertEqual((a.tolist(),b.tolist(),n,uncertain),([1],[2],2,0))

    def test_transport_selects_orientation_per_component(self):
        # Orthogonal planes have no reliable transport between them.
        x = np.arange(6.)[:,None]*np.ones((1,4))
        basis = np.repeat(np.eye(4).reshape(2,2,4),3,axis=0)
        flips = np.array([-1.,1.,-1.,1.,-1.,1.])
        basis[:,0] *= flips[:,None]
        j = np.tile(np.eye(2),(6,1,1))
        j[:,0,0] = flips*[1.,1.,-1.,-1.,1.,-1.]
        for direction in (1.,-1.):
            orient,bad,count = signs(x,basis,j@np.diag([direction,1.]))
            self.assertEqual((bad,count),(0,2))
            np.testing.assert_array_equal(orient,direction*flips*[1,1,1,-1,-1,-1])

    def test_adjust_only_changes_weak_direction(self):
        tangent = np.eye(6).reshape(3,2,6)
        w = np.vstack([np.diag([2.,s]) for s in (1.,-.01,.8)])
        updated,floor = adjust(np.zeros((3,6)),tangent,w,np.ones(3),.25)
        self.assertAlmostEqual(floor,.2)
        self.assertGreater(updated[3,1],.99*floor)
        expected = w.copy()
        expected[3,1] = floor
        np.testing.assert_allclose(updated,expected,atol=1.e-4)

    def test_endpoint_values_and_first_derivatives(self):
        def fitted(x,sigma):
            return x.square()+3.*sigma
        model = Endpoint(fitted,2.)
        x = torch.tensor([[.2,-.4]],dtype=torch.double)
        for delta in (-.001,0.,.04,.08):
            s = x.new_tensor([[(.01/.99+delta)/2.]])
            target = (lambda u,t:8*u) if delta<=0 else fitted
            torch.testing.assert_close(model(x,s),target(x,s))
            for v in ((torch.ones_like(x),torch.zeros_like(s)),
                      (torch.zeros_like(x),torch.ones_like(s))):
                actual = torch.func.jvp(model,(x,s),v)[1]
                expected = torch.func.jvp(target,(x,s),v)[1]
                torch.testing.assert_close(actual,expected)


if __name__=='__main__':
    unittest.main()
