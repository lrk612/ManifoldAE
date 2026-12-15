"""Check that local endpoint training cannot hide opposite derivatives."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from chord_base import observations,dataset
    from chord_train import regularizer,directions,disagreement,tail_loss
    from chord_margin import labels
    from chord_screen import screen
    from sector_split import conflicts
    from cross_derivative import feature
    from flow_test import heldout
    from join_train import slope
    from pilot import MoE_BottleneckNet,smooth


class TestChord(unittest.TestCase):
    def test_projection_thresholds_and_distance_cutoff(self):
        x = torch.tensor([[0.],[.01],[1.]],dtype=torch.double)
        for y,counts in ((-x,(2,2,2)),(.2*x,(0,2,2)),(.375*x,(0,0,2)),(x,(0,0,0))):
            row = screen(x,y,1.)
            self.assertEqual(row['pairs'],2)
            for key,t,n in zip(('reversed','quarter','half'),(0,.25,.5),counts):
                self.assertEqual(row[key],n)
                self.assertEqual(len(conflicts(x,y,1.,t)[0]),n)
        with self.assertRaises(ValueError):
            conflicts(x,x,1.,1.)

    def test_control_changes_only_added_teacher(self):
        t = {i:(i,dict(spatial=i+1,residual=-i)) for i in (3,6)}
        self.assertEqual(labels(t,{6},'quarter'),{3:(3,{'branch':-3}),6:(6,{'branch':-6})})
        self.assertEqual(labels(t,{6},'axis'),{3:(3,{'branch':-3}),6:(6,{'branch':7})})
        with self.assertRaises(ValueError):
            labels(t,{6},'bad')

    def test_tail_is_inactive_below_half_the_evaluation_tolerance(self):
        errors = torch.tensor([0.,.01,.035,.055],dtype=torch.double).square().requires_grad_()
        loss = tail_loss(errors,2)
        self.assertAlmostEqual(float(loss),.001)
        loss.backward()
        self.assertEqual(errors.grad[:2].abs().sum().item(),0.)
        self.assertTrue((errors.grad[2:]>0).all())

    def test_independent_projection_and_subsampling(self):
        rng = np.random.default_rng(11)
        raw = rng.standard_normal((16,400,3))
        a,b,c = [observations(raw,p,d) for p,d in [(17,9),(18,9),(17,10)]]
        torch.testing.assert_close(a.low,b.low)
        torch.testing.assert_close(torch.from_numpy(a.project_down(a.high.numpy())),a.low)
        self.assertFalse(torch.equal(a.high,b.high))
        self.assertFalse(torch.equal(a.low,c.low))
        np.testing.assert_array_equal(a.projection_matrix,c.projection_matrix)
        np.testing.assert_allclose(a.trajectories.std((0,1)),1.,atol=5.e-6)
        a.train_seed = 23
        with self.assertRaises(ValueError):
            heldout(a,23)
        with self.assertRaises(ValueError):
            dataset(20261207)

    def test_endpoint_derivatives_can_disagree_on_a_zero_secant(self):
        x = torch.tensor([[[-1.],[1.]],[[1.],[-1.]]],dtype=torch.double)
        residual = torch.zeros_like(x)
        residual[0] = x[0]**2
        self.assertEqual(slope(residual,x,1.,'difference').item(),0.)
        eps = .001
        p = x[0,:,0,None]+eps*x[0,:,0]
        y = torch.stack((p**2,torch.zeros_like(p))).view(2,1,2,1,2,1)
        self.assertAlmostEqual(disagreement(y,eps).item(),4.)
        self.assertAlmostEqual(disagreement(y.flip(0),eps).item(),4.)
        self.assertEqual(disagreement(y*0,eps).item(),0.)

    def test_plane_basis_and_normalization(self):
        torch.manual_seed(3)
        x = torch.randn(50,5,dtype=torch.double)
        x[:,2:] = 0.
        edges = torch.tensor([[1,3],[3,8]])
        basis = directions(x,edges,2,'plane')
        self.assertEqual(basis.shape,(2,2,2,5))
        torch.testing.assert_close(basis[:,0].transpose(1,2)@basis[:,0],
                                   torch.diag(x.new_tensor([1,1,0,0,0])).expand(2,5,5))
        d = directions(x,edges,2,'local')
        torch.testing.assert_close(d[:,0],d[:,1])
        torch.testing.assert_close(d.norm(dim=-1),x.new_ones(2,2,1))
        with self.assertRaises(ValueError):
            directions(x,edges,2,'wrong')

    def test_same_expert_order_at_both_endpoints_and_real_gradients(self):
        torch.manual_seed(5)
        net = smooth(MoE_BottleneckNet(64,intrinsic_dim=2,n_experts=4),6.).double()
        x = torch.randn(19,64,dtype=torch.double)
        edges = torch.tensor([[0,3],[2,5],[3,17]])
        choice = torch.tensor([1,0,1])
        u = torch.tensor([1,3,1,0,2,0])
        radius = x.new_tensor(2.)
        penalty = regularizer('local')(net,x,edges,radius**2)
        q = penalty(choice,u,0.)
        v = directions(x,edges,2,'local')[choice,:,0]
        pts = x[edges[choice]]
        def exact(ids):
            grads = []
            for p,d,k in zip(pts,v,ids):
                def f(t):
                    return net.autoencoder.decode(net.moe.experts[k](feature(net,t))[0])
                grads.append(torch.func.jvp(f,(p,),(d,))[1])
            return torch.stack(grads)
        delta = exact(u[:3])-exact(u[3:])
        torch.testing.assert_close(q,.0025*delta.square().sum(-1).amax(1).mean(),rtol=1.e-4,atol=1.e-15)
        avg = .5*(exact(u[:3])+exact(u[3:]))
        common = regularizer('aim')(net,x,edges,radius**2)(choice,u,0.)
        both = regularizer('coupled')(net,x,edges,radius**2)(choice,u,0.)
        torch.testing.assert_close(common,.0025*(avg-v).square().sum(-1).amax(1).mean(),rtol=1.e-4,atol=1.e-15)
        torch.testing.assert_close(both,common+q)
        q.backward()
        self.assertIsNone(net.autoencoder.encoder[0].weight.grad)
        self.assertGreater(float(net.moe.experts[1].encoder[0].weight.grad.norm()),0.)
        self.assertGreater(float(net.autoencoder.decoder[-1].weight.grad.norm()),0.)
        self.assertEqual(regularizer('double')(net,x,edges,1.)(choice,u,1.),.01)
        with self.assertRaises(ValueError):
            regularizer('bad')
