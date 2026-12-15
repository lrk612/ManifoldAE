"""Orientation checks for the learned-coordinate head on unoriented tangent frames."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from echo_rank import signed,votes,train_head,representation
    from pilot import MoE_BottleneckNet,smooth
    from verify import encode


class TestRank(unittest.TestCase):
    def test_signed_scale_and_transport(self):
        j = torch.tensor([[[3.,0.],[0.,-4.]],[[1.,1.],[1.,1.]]],dtype=torch.double)
        torch.testing.assert_close(signed(j),j.new_tensor([-2.4,0.]))
        torch.testing.assert_close(signed(j[:,:1,:1]),j.new_tensor([3.,1.]))
        with self.assertRaises(ValueError):
            signed(torch.eye(3)[None])
        x = np.arange(18.)[:,None]
        b = np.tile(np.eye(2,4),(len(x),1,1))
        s = np.ones(len(x))
        s[4] = -1.
        original = votes(x,b,s)
        self.assertTrue((original==1.).all())
        flips = np.where(np.arange(len(x))%3,-1.,1.)
        b[:,0] *= flips[:,None]
        torch.testing.assert_close(votes(x,b,s*flips),original*torch.from_numpy(flips))
        self.assertTrue((votes(x[:4],b[:4],s[:4])==0).all())

    def test_frozen_jvp_is_along_the_observation(self):
        torch.manual_seed(3)
        net = smooth(MoE_BottleneckNet(64,intrinsic_dim=2,n_experts=2),6).double()
        x = torch.randn(4,3,64,dtype=torch.double)
        v = torch.randn(4,3,2,64,dtype=torch.double)
        h,dh,gap = representation(net,x,v)
        self.assertAlmostEqual(float(gap.amin(-1).abs().max()),0)
        def f(t):
            return encode(net,(x[:,:,None]+t*v).flatten(0,2)).view_as(v)
        torch.testing.assert_close(dh,(f(1.e-5)-f(-1.e-5))/2.e-5)
        torch.testing.assert_close(h,f(0.)[:,:,0])

    def test_no_change_on_regular_map_and_bounded_motion_at_fold(self):
        torch.manual_seed(11)
        layer = torch.nn.Linear(3,2).double().requires_grad_(False)
        layer.weight.copy_(torch.eye(2,3,dtype=torch.double))
        z = torch.randn(32,3,dtype=torch.double)
        j = layer.weight.clone().repeat(32,1,1)
        s = torch.ones(32,dtype=torch.double)
        old = layer(z)
        normal = train_head(z,j,layer,s,.7)
        self.assertEqual(normal['calls'],0)
        self.assertTrue(torch.equal(old,layer(z)))
        j[-1,1] = z.new_tensor([0.,-.01,10.])
        fit = train_head(z,j,layer,s,.7)
        self.assertLess(fit['before'],0.)
        self.assertGreater(fit['after'],0.)
        self.assertLessEqual(fit['drift'],.01)
        torch.testing.assert_close(layer(z).mean(0),old.mean(0))
