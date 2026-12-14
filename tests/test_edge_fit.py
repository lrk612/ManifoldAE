"""Check signed edge separation, drift regularization, and observation-only shifts."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from edge_fit import Shift,deficit,design,directions,solve,interior


def crossing():
    # The unique shortest separation translates the first chord by .25 in +x.
    return torch.tensor([[[0.,0.],[-.25,0.],[2.,0.]],[[0.,0.],[0.,-.75],[0.,1.]]],
                        dtype=torch.double)


class EdgeFitTests(unittest.TestCase):
    def test_correction_and_first_derivative_vanish_on_shared_support(self):
        s = torch.tensor([[0.,0.,-8.],[1.,.5,0.],[2.,3.,0.],[3.,0.,0.],[1.5,0.,-1.]],
                         dtype=torch.double)
        y,dy = torch.func.jvp(lambda a:interior(a,0),(s,),(s.new_tensor([1.,0.,0.]).expand_as(s),))
        torch.testing.assert_close(y[:,0],s.new_tensor([0.,0.,0.,1.,.5]))
        torch.testing.assert_close(dy[:,0],s.new_tensor([0.,0.,0.,0.,.75]))
        torch.testing.assert_close(interior(s+12,0),y)

    def test_signed_normal_to_crossing_and_rotated_copy(self):
        z = crossing()
        R = z.new_tensor([[.6,.8],[-.8,.6]])
        arcs = torch.stack([z,z.flip(0),z@R+3.])
        axis,value,depth = directions(arcs)
        torch.testing.assert_close(axis,z.new_tensor([[1.,0.],[-1.,0.],[.6,.8]]))
        torch.testing.assert_close(depth,z.new_full((3,),.25))
        torch.testing.assert_close(value[0],z[:,:,0])
        torch.testing.assert_close(value[2]-value[2,0,0],value[0])
        with self.assertRaises(ValueError):
            directions(torch.zeros_like(arcs))

    def test_point_hit_does_not_imply_segment_clearance(self):
        _,value,depth = directions(crossing()[None])
        margin = value.new_tensor([.04])
        value[:,0,0] += .10
        self.assertAlmostEqual(float(deficit(value,margin,depth,'point')),0.)
        self.assertAlmostEqual(float(deficit(value,margin,depth,'reach')),.19)
        self.assertAlmostEqual(float(deficit(value,margin,depth,'span')),.29)

    def test_all_solvers_against_autograd_objective(self):
        g = torch.Generator().manual_seed(87)
        z = crossing()
        arcs = torch.stack([z,z.flip(2).roll(1,1).flip(0)*.6])
        axis,value,depth = directions(arcs)
        G = torch.randn(2,2,3,4,generator=g,dtype=z.dtype)*.4
        margin = z.new_tensor([.04,.07])
        for tag in ('point','reach','span'):
            def objective(u):
                shifted = arcs+G@u
                a,b = shifted.unbind(1)
                gap = torch.einsum('nijd,nd->nij',a[:,:,None]-b[:,None,:],axis)
                goal = margin+(depth if tag=='reach' else 0.)
                if tag!='span':
                    gap = gap[:,:1,:1]
                miss = (goal[:,None,None]-gap).relu()
                return .5*(miss.square().mean()+u.square().sum())
            u0 = z.new_zeros(4,2,requires_grad=True)
            grad, = torch.autograd.grad(objective(u0),u0)
            F = (G if tag=='span' else G[:,:,:1]).flatten(0,2)
            rate = 1./(1.+4.*torch.linalg.matrix_norm(F,2).square()/len(F))
            first = solve(G,axis,value,depth,margin,tag,1)
            torch.testing.assert_close(first,-rate*grad,atol=1.e-12,rtol=1.e-12)
            result = solve(G,axis,value,depth,margin,tag,120).requires_grad_()
            loss = objective(result)
            self.assertLess(loss.item(),objective(u0).item())
            self.assertLess(torch.autograd.grad(loss,result)[0].norm().item(),1.e-8)

    def test_design_metric_equals_point_and_edge_drift(self):
        g = torch.Generator().manual_seed(2)
        x = torch.randn(32,4,generator=g,dtype=torch.double)
        arcs = x[:12].view(2,2,3,4)
        i,j = torch.arange(15),torch.arange(1,16)
        c,w,A,L,G = design(x,torch.stack([i,j],1),arcs,1.)
        coef = torch.randn(len(c),2,generator=g,dtype=x.dtype)
        drift = A@coef
        expected = (.1*drift.square().sum()/len(x)+.5*(drift[i]-drift[j]).square().sum()/len(i)
                    +1.e-5*coef.square().sum())
        u = L.T@coef
        torch.testing.assert_close(u.square().sum(),expected)
        torch.testing.assert_close(G@u,drift[:12].view(2,2,3,2))

    def test_shift_separates_coincident_codes_and_attenuates_noise(self):
        c = torch.tensor([[0.,0.,0.],[2.,0.,0.]],dtype=torch.double)
        w = c.new_tensor([1.,1.])
        coef = c.new_tensor([[1.,0.],[-1.,0.]])
        h = torch.cat([c.new_zeros(2,2),c,c.new_full((2,1),.99)],1)
        layer = Shift(lambda v:v[:,:2],c,w,coef)
        clean = layer(h)
        self.assertEqual(clean.shape,(2,2))
        self.assertGreater(clean[0,0],0.)
        torch.testing.assert_close(clean[0],-clean[1])
        noisy = h.clone()
        noisy[:,-1] = .5
        strength = (1./3+(.01/.99)**2)/(1./3+1.)
        torch.testing.assert_close(layer(noisy),clean*strength)
        batch = torch.cat([noisy.flip(0),h])
        torch.testing.assert_close(layer(batch),torch.cat([layer(row) for row in batch.split(1)]))


if __name__=='__main__':
    unittest.main()
