"""CPU checks for the training-only projected derivative penalty."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from basin_tangent import stencil,Tangent,Tail


class TestTangent(unittest.TestCase):
    def test_tail_uses_directions_of_the_same_probe(self):
        u = torch.zeros(32,2)
        u[:3] = torch.tensor([[4.,4.],[0.,10.],[3.,2.]])
        self.assertEqual(float(Tail.reduce(u)),4.5)
        self.assertEqual(float(Tangent.reduce(u)),23/64)

    def setUp(self):
        x = torch.randn(42,2,dtype=torch.double,generator=torch.Generator().manual_seed(18))
        self.x = torch.nn.functional.pad(x,(0,62))
        self.scale = self.x.square().sum(1).mean()

    def test_plane_and_independent_rng(self):
        state = torch.get_rng_state()
        p,b,eps = stencil(self.x,2,self.scale,11)
        torch.testing.assert_close(state,torch.get_rng_state())
        self.assertEqual(p.shape,(42,2,2,2,64))
        torch.testing.assert_close((p[:,:,:,0]-p[:,:,:,1])/(2*eps),b[:,None].expand(-1,2,-1,-1))
        torch.testing.assert_close(p[:,0,:,0].lerp(p[:,0,:,1],.5),self.x[:,None].expand(-1,2,-1))
        torch.testing.assert_close(b@b.mT,torch.eye(2,dtype=b.dtype).expand(42,2,2))
        self.assertLess(float(b[:,:,2:].abs().max()),1.e-12)

    def test_identity_and_collapsed_axis(self):
        def layer(m,n):
            block = nn.Sequential(nn.Linear(m,n),nn.Identity(),nn.Linear(n,n)).double()
            with torch.no_grad():
                for op in (block[0],block[2]):
                    nn.init.eye_(op.weight)
                    nn.init.zeros_(op.bias)
            return block
        x = self.x
        expert = SimpleNamespace(encoder=layer(64,2),decoder=layer(2,64))
        base = SimpleNamespace(encode=lambda x,t:x/t,decode=lambda h:h)
        net = SimpleNamespace(moe=SimpleNamespace(experts=[expert]),autoencoder=base)
        ids = torch.arange(len(x))
        penalty = Tangent(net,x,None,ids,torch.zeros_like(ids),self.scale,17)
        self.assertLess(float(penalty.loss(net,None,ids).detach()),1.e-20)
        with torch.no_grad():
            expert.encoder[0].weight[0].zero_()
        loss = penalty.loss(net,None,ids)
        self.assertAlmostEqual(float(loss.detach()),.005)
        loss.backward()
        self.assertGreater(float(expert.encoder[0].weight.grad.norm()),0.)
