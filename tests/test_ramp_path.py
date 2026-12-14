"""Monotone calibration and differential controls on known small networks."""
from itertools import product
from pathlib import Path
import copy
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from ramp_band import deficits,pairs
    from ramp_fit import alternatives
    from ramp_joint import paths
    from ramp_path import Scheduled,blend,grid_risk,solve
    from ramp_safe import apply_chart,cycle_error,tail_loss
    from core.model import MoE_BottleneckNet
    from core.phase2 import sampling_prediction


class Calibration(unittest.TestCase):
    def test_dp_against_enumeration(self):
        cost = np.random.default_rng(394).normal(size=(4,3,3))
        path = solve(cost)
        candidates = []
        for first in product(range(3),repeat=6):
            q = np.array((*first,2,2)).reshape(4,2)
            if np.isin(np.diff(q,axis=0),[0,1]).all():
                candidates.append(sum(cost[t,i,j] for t,(i,j) in enumerate(q)))
        self.assertAlmostEqual(sum(cost[t,i,j] for t,(i,j) in enumerate(path)),min(candidates))
        self.assertEqual(path[-1].tolist(),[2,2])
        self.assertTrue(np.isin(np.diff(path,axis=0),[0,1]).all())

    def test_invalid_risk(self):
        for a in (np.ones((2,1,1)),np.ones((3,2,3)),np.full((3,2,2),np.nan)):
            with self.assertRaises(ValueError):
                solve(a)

    def test_per_expert_includes_disagreement(self):
        y = torch.tensor([[[[2.],[-2.]]],[[[1.],[1.]]]])
        x = torch.zeros(1,1)
        w = torch.tensor([[[.5,.5]],[[1.,0.]]])
        c = grid_risk(w,y,x,.5)
        torch.testing.assert_close(c[...,0],torch.tensor([[16.,4.],[16.,4.]]))
        torch.testing.assert_close(c[...,1],torch.tensor([[0.,4.],[16.,4.]]))

    def test_joint_paths_only_use_fit_corruptions(self):
        c = np.random.default_rng(19).random((9,4,4,4))
        a = paths(c)
        c[...,2:] = 1.e20
        for k,p in paths(c).items():
            np.testing.assert_array_equal(a[k],p)
            self.assertEqual(p[-1].tolist(),[3,3])

    def test_fixed_diagnostics(self):
        path = np.array([[0,1],[1,1],[2,2]])
        v = alternatives(path,2)
        np.testing.assert_array_equal(v['last'],[[0,0],[0,0],[2,2]])
        np.testing.assert_array_equal(v['gate'],[[2,0]]*3)
        np.testing.assert_array_equal(v['inverse'],[[0,2]]*3)
        np.testing.assert_array_equal(v['path'],path)


class Network(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(18)
        self.a = MoE_BottleneckNet(4,bottleneck_dim=6,n_experts=3)
        self.b = copy.deepcopy(self.a)
        self.b.moe.gate.expert_embeddings.data.add_(3.)
        self.b.moe.experts[0].decoder[2].bias.data.add_(4.)

    def test_parameter_interpolation(self):
        m = blend(self.a,self.b,.25,.75)
        torch.testing.assert_close(m.moe.gate.expert_embeddings,
                                   self.a.moe.gate.expert_embeddings+.75)
        torch.testing.assert_close(m.moe.experts[0].decoder[2].bias,
                                   self.a.moe.experts[0].decoder[2].bias+3.)
        self.b.moe.experts[0].encoder[0].bias.data.add_(.1)
        with self.assertRaises(ValueError):
            blend(self.a,self.b,0,1)

    def test_ordered_pairs_strict_margin(self):
        scores = torch.tensor([[.5,.4,0.],[.8,0.,.2],[.45,.4,.35]])
        i,k = pairs(scores)
        observed = set(map(tuple,torch.cat([i[:,None],k],1).tolist()))
        self.assertEqual(observed,{(0,0,1),(0,1,0),*((2,a,b) for a,b in product(range(3),repeat=2)
                                                   if a!=b)})
        self.assertEqual(len(i),8)

    def test_two_equal_logits_can_both_leave_support(self):
        s = torch.tensor([[0.,0.,0.],[3.,3.,3.7]])
        k = torch.tensor([[0,1],[1,0]])
        torch.testing.assert_close(deficits(s,k),torch.tensor([[0.,0.],[.7,.7]]))

    def test_sampler_soft_hard_and_common_encoder(self):
        bank = {(0,0):self.a,(1,1):self.b,(0,1):blend(self.a,self.b,0,1)}
        net = Scheduled([.5,.75,1.],[(0,0),(0,1),(1,1)],bank)
        x = torch.randn(9,4)
        for t,m in net.route.items():
            cond = x.new_full((len(x),1),t)
            h = self.a.autoencoder.encode(x,cond)
            y = torch.stack([self.a.autoencoder.decode(e(h)[0]) for e in m.moe.experts],1)
            g = m.moe.gate(h).softmax(1)
            z,w = sampling_prediction(net,x,cond,.4)
            torch.testing.assert_close(w,g)
            torch.testing.assert_close(z,(g[:,:,None]*y).sum(1))
            hard,_ = sampling_prediction(net,x,cond,.4,True)
            torch.testing.assert_close(hard,y[torch.arange(len(x)),g.argmax(1)])
        first = x.new_full((len(x),1),.25)
        torch.testing.assert_close(sampling_prediction(net,x,first,.4)[0],self.a.autoencoder(x,first))
        first[0] = .5
        with self.assertRaises(ValueError):
            net(x,first)

    def test_tail_uses_only_members(self):
        s = torch.tensor([[.4,0.,-.1]])
        y = torch.tensor([[[.02],[.04],[1.]]],requires_grad=True)
        t = tail_loss(s,y,torch.zeros(1,1),1.)
        self.assertAlmostEqual(t.item(),.015**2)
        t.backward()
        torch.testing.assert_close(y.grad,torch.tensor([[[0.],[.03],[0.]]]))

    def test_chart_vectorization(self):
        h = torch.randn(9,6)
        k = torch.arange(9)%3
        z = apply_chart(self.a,'encoder',h,k)
        out = apply_chart(self.a,'decoder',z,k)
        ref = torch.stack([self.a.moe.experts[j](u)[0] for u,j in zip(h,k)])
        torch.testing.assert_close(out,ref)

    def test_exact_roundtrip_and_change_of_scale(self):
        class Identity(nn.Module):
            def encode(self,x,t):
                return x/t
            def decode(self,h):
                return h
        def linear(scale):
            q = nn.Sequential(nn.Linear(2,2),nn.Identity(),nn.Linear(2,2))
            q[0].bias.data.zero_()
            q[2].bias.data.zero_()
            q[0].weight.data.copy_(torch.eye(2)*scale)
            q[2].weight.data.copy_(torch.eye(2))
            return q.double()
        self.a.autoencoder = Identity()
        for j,e in enumerate(self.a.moe.experts):
            e.encoder,e.decoder = linear(j+1),linear(1./(j+1))
        z = torch.randn(4,2,dtype=torch.double)
        i = torch.arange(4)%2
        eps = z.new_full((len(i),),.002)
        basis = torch.cat((torch.eye(2),-torch.eye(2))).double()
        def evaluate():
            return cycle_error(self.a,z,i,1-i,eps,basis)
        self.assertLess(float(evaluate().detach().max()),1.e-22)
        self.a.moe.experts[0].decoder = linear(1.5)
        error = evaluate()
        torch.testing.assert_close(error,z.new_full((4,),.25))
        error.sum().backward()
        self.assertGreater(self.a.moe.experts[1].decoder[0].weight.grad.norm().item(),0.)
