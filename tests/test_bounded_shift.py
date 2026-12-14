"""Check kernel bounds and the directional ridge update without a trained network."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from bounded_shift import bounded,design,fit,kernel,normal_fit


class BoundedShiftTests(unittest.TestCase):
    def setUp(self):
        t = torch.linspace(-1.,1.,32,dtype=torch.double)
        self.x = torch.stack((t,t.square(),t.sin()),1)

    def test_kernel_value_and_directional_derivative(self):
        x = self.x[::5]
        c = self.x[1::4]
        v = x.roll(1,1)
        value,grad = torch.func.jvp(lambda y:kernel(y,c),(x,),(v,))
        gap = x[:,None]-c
        expected = (-.5*gap.square().sum(2)).exp()
        torch.testing.assert_close(value,expected)
        torch.testing.assert_close(grad,-expected*(gap*v[:,None]).sum(2))
        self.assertGreater(float(value.sum(1).min()),1.)

    def test_outlying_centers_one_width_apart(self):
        for dtype,offset in [(torch.float32,4096.),(torch.float64,1.e8)]:
            with self.subTest(dtype=dtype):
                c = torch.tensor([[offset,offset],[offset,offset+1]],dtype=dtype)
                expected = (-.5*(c[:,None]-c).square().sum(2)).exp()
                torch.testing.assert_close(kernel(c,c),expected)

    def test_field_kernel_preserves_order_and_jvp_across_blocks(self):
        # One varying component gives an analytic check across a 256-row block.
        x = torch.zeros(257,256,dtype=torch.float32)
        x[:,0] = torch.linspace(-2.,2.,len(x))
        c = x[1::4]
        v = torch.zeros_like(x)
        v[:,0] = x[:,0]+1.
        y,dy = torch.func.jvp(lambda t:kernel(t,c),(x,),(v,))
        diff = x[:,0:1]-c[:,0]
        expected = (-.5*diff.square()).exp()
        torch.testing.assert_close(y,expected)
        torch.testing.assert_close(dy,-expected*diff*v[:,0:1])
        self.assertEqual(kernel(x[:0],c).shape,(0,64))
        with self.assertRaises(ValueError):
            kernel(x,c[:,:-1])

    def test_global_bound_and_invertible_displacement(self):
        basis = design(self.x)
        origin,width,c,_,gram,_ = basis
        W = 4*c.flip(1)
        shift,log = bounded(basis,W,limit=.35)
        # Independent certificate in output space rather than center space.
        bound = torch.linalg.eigvalsh(W.T@gram@W)[-1].sqrt()/width
        self.assertAlmostEqual(log['before'],float(bound),places=9)
        self.assertAlmostEqual(log['after'],.35)
        torch.testing.assert_close(shift.coeff,W*(.35/bound))
        x = torch.cat((self.x,origin+width*c,2*self.x,100*self.x))
        jac = torch.func.vmap(torch.func.jacfwd(lambda v:shift(v[None])[0]))(x)
        self.assertLessEqual(float(torch.linalg.matrix_norm(jac,ord=2).max()),.35+1.e-12)
        sv = torch.linalg.svdvals(jac+torch.eye(x.size(1),dtype=x.dtype))
        self.assertGreaterEqual(float(sv.min()),.65-1.e-12)
        self.assertLessEqual(float(sv.max()),1.35+1.e-12)
        torch.testing.assert_close(shift(100*self.x),torch.zeros_like(self.x))

    def test_zero_and_small_updates_are_not_amplified(self):
        basis = design(self.x)
        for w in [0.,1.e-5]:
            W = w*basis[2]
            shift,log = bounded(basis,W)
            self.assertEqual(log['shrink'],1.)
            torch.testing.assert_close(shift.coeff,W)
        for limit in [0.,1.,-1.,float('nan')]:
            with self.assertRaises(ValueError):
                bounded(basis,W,limit)

    def test_missing_or_coincident_sites_leave_the_identity(self):
        for n in (0,1,12):
            x = self.x[:1].expand(n,-1)
            normals = (torch.empty(0,dtype=torch.long),x[:0])
            results = fit(x,torch.ones_like(x),normals)
            self.assertEqual(len(results),2)
            for layer,log in results:
                self.assertEqual((log['centers'],log['after']),(0,0.))
                torch.testing.assert_close(layer(self.x),torch.zeros_like(self.x))

    def test_normal_fit_matches_direct_primal_system(self):
        # Two different normals constrain the same training site.
        _,_,_,A,_,chol = design(self.x)
        index = torch.tensor([1,1,7,9,9])
        unit = self.x.new_tensor([[1,0,0],[0,1,0],[.6,0,.8],[0,0,1],[0,0,1]])
        r = self.x.square().roll(1,1)
        W = torch.cholesky_solve(A.T@r,chol)
        torch.testing.assert_close(normal_fit(A,r,chol,W,index[:0],unit[:0]),W)
        # All kernel values may underflow for a distant group of observations.
        torch.testing.assert_close(normal_fit(0*A,r,chol,W,index,unit),W)
        actual = normal_fit(A,r,chol,W,index,unit)
        # Vectorize rows of W. Each normal adds one scalar observation to the
        # full ridge system. Solve directly without the dual Gram matrix.
        H = torch.kron((chol@chol.T).contiguous(),torch.eye(3,dtype=A.dtype))
        B = (A[index,:,None]*unit[:,None]).flatten(1)
        rhs = (unit*r[index]).sum(1)
        leverage = (B*torch.linalg.solve(H,B.T).T).sum(1).mean()
        target = (A.T@r).flatten()+B.T@rhs/leverage
        expected = torch.linalg.solve(H+B.T@B/leverage,target).reshape_as(W)
        torch.testing.assert_close(actual,expected,atol=1.e-10,rtol=1.e-9)
        self.assertLess(float((B@actual.flatten()-rhs).norm()),
                        float((B@W.flatten()-rhs).norm()))


if __name__=='__main__':
    unittest.main()
