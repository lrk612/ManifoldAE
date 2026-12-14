"""Implicit level sets and ordered chart checks on independent observations."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from implicit_fit import Level,basis,coefficients,fit,indices
    from implicit_grid import audit


def circle(n,offset=0.):
    t = (torch.arange(n,dtype=torch.double)+offset)*(2*torch.pi/n)
    return torch.stack((t.cos(),t.sin()),1)


class ImplicitFitTests(unittest.TestCase):
    def test_rotated_lift_on_held_out_angles(self):
        rng = torch.Generator().manual_seed(71)
        q = torch.linalg.qr(torch.randn(64,3,generator=rng,dtype=torch.double)).Q
        center = torch.linspace(-.1,.1,64,dtype=torch.double)
        train = center+circle(128)@q[:,:2].T
        level,row = fit(train,1)
        self.assertEqual((row['rank'],row['degree'],row['equations']),(2,2,1))
        u = circle(128,.5)
        target = center+u@q[:,:2].T
        perturbed = center+1.03*u@q[:,:2].T+.07*q[:,2]
        torch.testing.assert_close(level(perturbed),target,atol=2.e-8,rtol=0.)
        tangent = torch.stack((-u[:,1],u[:,0]),1)@q[:,:2].T
        _,v = torch.func.jvp(level,(target,),(tangent,))
        torch.testing.assert_close(v,tangent,atol=1.e-9,rtol=0.)
        _,normal = torch.func.jvp(level,(target,),(target-center,))
        self.assertLess(float(normal.norm(dim=1).max()),2.e-9)

    def test_two_independent_normals(self):
        def product(offset):
            u = circle(15,offset).repeat_interleave(14,dim=0)
            v = circle(14,offset).repeat(15,1)
            return torch.cat((u,v),1)
        level,row = fit(product(0),2)
        self.assertEqual((row['rank'],row['degree'],row['equations']),(4,2,2))
        x = product(.5)
        y = x*x.new_tensor([1.02,1.02,.98,.98])
        torch.testing.assert_close(level(y),x,atol=2.e-8,rtol=0.)
        _,v = torch.func.jvp(level,(x,),(y-x,))
        self.assertLess(float(v.norm(dim=1).max()),1.e-8)

    def test_values_and_gradients_with_repeated_powers(self):
        terms = basis(2,3)
        a = torch.zeros(len(terms),2,dtype=torch.double)
        a[terms.index(())] = a.new_tensor([2.,-3.])
        a[terms.index((0,0,1)),0] = 4
        a[terms.index((1,1,1)),1] = -2
        model = Level(a.new_zeros(2),torch.eye(2,dtype=a.dtype),indices(terms,2,3),
                      coefficients(terms,2,a))
        u = a.new_tensor([[0.,0.],[1.5,-2.],[.5,0.],[0.,1.]])
        x,y = u.T
        val,grad = model.values(u)
        torch.testing.assert_close(val,torch.stack((2+4*x*x*y,-3-2*y**3),1))
        expected = torch.stack((8*x*y,4*x*x,torch.zeros_like(x),-6*y*y),1)
        torch.testing.assert_close(grad,expected.reshape(-1,2,2))

    def test_decline_unsupported_clouds(self):
        rng = torch.Generator().manual_seed(35)
        def noise(*shape):
            return torch.randn(*shape,generator=rng,dtype=torch.double)
        for x,d,rank in [(circle(256)+.05*noise(256,2),1,2),
                         (noise(128,64),2,64),(noise(128,2),2,2)]:
            with self.subTest(rank=rank,d=d):
                level,row = fit(x,d)
                self.assertIsNone(level)
                self.assertEqual((row['rank'],row['degree'],row['equations']),(rank,0,0))


class ImplicitGridTests(unittest.TestCase):
    @staticmethod
    def network(shift):
        base = SimpleNamespace(encode=lambda x,t:x/t,decode=lambda h:h)
        experts = [lambda h:(h+shift,None),lambda h:(h,None),lambda h:(h,None)]
        return SimpleNamespace(autoencoder=base,moe=SimpleNamespace(gate=lambda h:h,experts=experts))

    def test_ordered_pairs_and_strict_boundary(self):
        x = torch.tensor([[0.,0.,0.],[0.,-.25,-.5],[0.,-.5,-1.]],dtype=torch.double)
        # Supports have size 3,2,1. Only 0 -> 1 fails, once exactly on the boundary.
        result = audit(self.network(x.new_tensor([0.,-.5,0.])),x)
        self.assertEqual((result['ordered_pairs'],result['outside']),(8,2))
        self.assertAlmostEqual(result['minimum'],-.25)
        self.assertAlmostEqual(result['worst'],.5/(x-x.mean(0)).square().sum(1).mean().sqrt().item())

    def test_absent_overlap_has_no_margin(self):
        x = torch.tensor([[1.,0.,0.],[0.,1.,0.]],dtype=torch.double)
        result = audit(self.network(0.),x)
        self.assertEqual(result['ordered_pairs'],0)
        self.assertIsNone(result['minimum'])


if __name__=='__main__':
    unittest.main()
