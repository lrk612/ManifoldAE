"""Training-only boundary probes and frozen-gate differentiation."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from sector_domain import DomainGuard, feature, rim_points, sensitivity


class IdentityMap(nn.Module):
    def encode(self,x,t):
        return x/t

    def decode(self,h):
        return h


def fixture(d=1):
    net = nn.Module()
    net.autoencoder = IdentityMap()
    net.moe = nn.Module()
    net.moe.gate = nn.Linear(d,2)
    net.moe.gate.weight.data.zero_()
    net.moe.gate.weight.data[0,0] = 2.
    net.moe.gate.bias.data.zero_()
    net.moe.experts = nn.ModuleList([nn.Module(),nn.Module()])
    for expert in net.moe.experts:
        for key in ('encoder','decoder'):
            layers = nn.Sequential(nn.Linear(d,d),nn.Identity(),nn.Linear(d,d))
            for layer in (layers[0],layers[2]):
                nn.init.eye_(layer.weight)
                nn.init.zeros_(layer.bias)
            setattr(expert,key,layers)
    net.double().requires_grad_(False)
    x = torch.zeros(16,d,dtype=torch.double)
    x[:,0] = torch.linspace(-.75,.75,16,dtype=x.dtype)
    return net,x


def args(net,x):
    h = feature(net,x)
    scores = net.moe.gate(h)
    idx,k = (scores>=scores.amax(1,keepdim=True)-.5).nonzero().T
    return net,x,h,idx,k,x.new_tensor(1.),17


class TestSectorDomain(unittest.TestCase):
    def test_membership_edge_without_winner_switch(self):
        net,x = fixture()
        x = x[x[:,0]>0]
        score = net.moe.gate(x)
        points,i,j = rim_points(net,x,score)
        self.assertGreater(len(i),0)
        self.assertTrue((i==0).all() and (j==1).all())
        self.assertTrue(((points[:,0]<.25)&(points[:,0]>.2499)).all())
        # Non-zero signed contrast gradient also when the target already wins.
        norm = sensitivity(net,x,torch.zeros(len(x),dtype=torch.long),x.new_tensor(4.))
        torch.testing.assert_close(norm,x.new_full((len(x),),4.))

    def test_equal_probes_losses_and_gradients(self):
        for d in (1,2):
            net,x = fixture(d)
            inputs = args(net,x)
            state = torch.get_rng_state()
            plain,hinge,rim = [DomainGuard(*inputs,m) for m in ('plain','hinge','rim')]
            self.assertTrue(rim.observed and rim.rim)
            for other in (plain,hinge):
                torch.testing.assert_close(other.bank,rim.bank)
                torch.testing.assert_close(other.points,rim.points)
            a = torch.arange(len(rim.bank))
            ids = rim.bank[a]
            for expert in net.moe.experts:
                expert.decoder.requires_grad_(True)
            gap = 2*rim.points[ids,0]*(2*rim.dst[ids]-1)
            self.assertLess(float(plain.loss(net,x,a).detach()),1.e-24)
            torch.testing.assert_close(hinge.loss(net,x,a),.01*(gap-.4).relu().square().mean())
            loss = rim.loss(net,x,a)
            torch.testing.assert_close(loss,(gap-.498).relu().square().mean())
            loss.backward()
            self.assertTrue(all(p.grad is None for p in net.moe.gate.parameters()))
            self.assertTrue(any(e.decoder[2].bias.grad.abs().sum()>0 for e in net.moe.experts))
            torch.testing.assert_close(torch.get_rng_state(),state)

    def test_empty_overlap_only_reconstructs(self):
        net,x = fixture()
        net.moe.gate.bias.data[0] = 4.
        net.moe.experts[0].decoder[2].bias.data[0] = .2
        for mode in ('plain','hinge','rim'):
            guard = DomainGuard(*args(net,x),mode)
            self.assertEqual(guard.fallback,1)
            torch.testing.assert_close(guard.loss(net,x,torch.arange(16)),x.new_tensor(.01))
        with self.assertRaises(ValueError):
            DomainGuard(*args(net,x),'unsupported')
