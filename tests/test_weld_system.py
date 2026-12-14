"""CPU checks for coupled decoder derivatives and within-chart regularization."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from weld_smooth import local_edges,smooth
    from weld_system import basis,coupling,directions,moments,solve,system


class WeldSystemTests(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(833)
        self.sample = lambda *shape:torch.randn(*shape,dtype=torch.double,generator=gen)

    def test_pair_position_and_direction_gradients(self):
        x,v = self.sample(11,3),self.sample(11,3)
        a,b = self.sample(3,2),self.sample(3,2)
        weight = torch.arange(11,dtype=x.dtype)/55
        def design(u):
            z = torch.stack(((u@a).sin(),(u@b).tanh()),1)
            zero = torch.zeros_like(z[:,0])
            return torch.stack((torch.cat((z[:,0],zero),1),torch.cat((zero,z[:,1]),1)),1)
        def residual(u):
            return torch.stack((u.sin()-u,u.square()-u),1)
        for derivative in (False,True):
            def evaluate(fn):
                return torch.func.jvp(fn,(x,),(v,))[1] if derivative else fn(x)
            F,R = evaluate(design),evaluate(residual)
            for anchor in (0.,1.,2.5):
                H,g = coupling(F,R,weight,anchor)
                w = self.sample(4,3).requires_grad_()
                err = evaluate(lambda u:residual(u)+design(u)@w)
                mismatch = (err[:,0]-err[:,1]).square().sum(1)
                loss = weight@(mismatch+anchor*err.square().sum(2).mean(1))
                grad, = torch.autograd.grad(loss,w)
                torch.testing.assert_close(grad,2*(H@w-g))
                torch.testing.assert_close((H,g),coupling(F.flip(1),R.flip(1),weight,anchor))

    def test_ridge_and_combined_solution(self):
        F,R = self.sample(8,2,4),self.sample(8,2,3)
        A,b = self.sample(5,4),self.sample(5,3)
        H,g = system([1,3],b)
        self.assertEqual(g.shape,(4,3))
        torch.testing.assert_close(H,torch.eye(4,dtype=b.dtype)*.0025)
        fit = solve((H,g),moments(A,b,b.new_ones(5)),coupling(F,R,b.new_ones(8),0.))
        mat = torch.cat((A,F[:,0]-F[:,1],.05*torch.eye(4,dtype=b.dtype)))
        target = torch.cat((-b,R[:,1]-R[:,0],g))
        torch.testing.assert_close(fit,torch.linalg.lstsq(mat,target).solution)

    def test_whitening_and_coincident_codes(self):
        z = self.sample(40,2)
        layer = basis(z,z[:0],3,10)
        h = (z-layer.mean)@layer.W
        torch.testing.assert_close(h.T@h/len(z),torch.eye(2,dtype=z.dtype))
        self.assertTrue((layer.design(z).sum(1)<1.).all())
        one = z.new_ones(12,2)
        flat = basis(one,one,3,8)
        self.assertEqual(len(flat.c),1)
        torch.testing.assert_close(flat(one),z.new_zeros(12,3))

    def test_nearest_plane_energy_and_scale(self):
        train = self.sample(16,3)
        train[:,2] = 0.
        train = torch.cat((train,train.new_tensor([[0.,0.,50.]])))
        pts = train[:2]*.5
        q = directions(train,pts,2)
        energy = (train[:16]-pts[:,None]).square().sum(2).mean(1)
        plane = train.new_tensor([1.,1.,0.]).diag()
        torch.testing.assert_close(q.mT@q,.5*energy[:,None,None]*plane)
        scaled = directions(7*train+3,7*pts+3,2)
        torch.testing.assert_close(scaled.mT@scaled,49*(q.mT@q))

    def test_unsupported_plane_has_no_weight(self):
        line = self.sample(10,1)@self.sample(1,4)
        q = directions(line,line[:2],2)
        torch.testing.assert_close(q,torch.zeros_like(q))
        with self.assertRaises(ValueError):
            directions(line,line[:2],5)

    def test_nearest_edges_across_blocks(self):
        x = self.sample(259,3)
        x[-1] = x[0]
        i,j,d = map(torch.cat,zip(*local_edges(x,3)))
        dist = (x[:,None]-x).norm(dim=2)
        # Coincident points tie when queried by a third point. Either index is valid.
        closest = dist.masked_fill(dist<=1.e-12,torch.inf).sort(1).values[:,:3]
        torch.testing.assert_close(i,torch.arange(len(x)).repeat_interleave(3))
        self.assertEqual(len((i*len(x)+j).unique()),len(i))
        torch.testing.assert_close(d,closest.flatten())
        torch.testing.assert_close(d,dist[i,j])

    def test_smooth_matches_direct_weighted_secants(self):
        states = []
        for n in (6,20):
            z,x,y = self.sample(n,2),self.sample(n,3),self.sample(n,3)
            states.append((basis(z,z[:0],3,8),z,x,y,None,None))
        H,g = smooth(states,x,.7)
        w = self.sample(len(H),3).requires_grad_()
        terms = []
        for (m,z,x,y,_,_),block in zip(states,w.split([len(s[0].c) for s in states])):
            err = y-x+m.design(z)@block
            for i in range(len(x)):
                dist = (x[i]-x).norm(dim=1)
                j = dist.argsort()[1:17]
                terms.append(((err[i]-err[j])*.7/dist[j,None]).square().sum(1))
        grad, = torch.autograd.grad(torch.cat(terms).mean(),w)
        torch.testing.assert_close(grad,2*(H@w-g))
        torch.testing.assert_close(smooth(states,x,1.4),(4*H,4*g))

    def test_invalid_pairs_and_empty_secants(self):
        z = self.sample(5,2)
        with self.assertRaises(ValueError):
            moments(z,z,z.new_ones(5,1))
        with self.assertRaises(ValueError):
            coupling(z[:,None],z[:,None],z.new_ones(5),1.)
        with self.assertRaises(ValueError):
            smooth([(basis(z,z[:0],2,4),z,z*0,z,None,None)],z,.1)


if __name__=='__main__':
    unittest.main()
