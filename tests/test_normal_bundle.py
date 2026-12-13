"""Normal probes on a line with two differently scaled local coordinates."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1] / 'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from guard import differential
    from normal_bundle import project


def lines():
    # Both coordinates describe the horizontal axis, with opposite orientations.
    def linear(a):
        w = torch.tensor(a,dtype=torch.double)
        m = nn.Linear(w.shape[1],len(w)).double()
        with torch.no_grad():
            m.weight.copy_(w)
            m.bias.zero_()
        return m
    def branch(scale):
        enc = nn.Sequential(linear([[scale,0.]]),nn.Identity(),linear([[1.]]))
        dec = nn.Sequential(linear([[1.]]),nn.Identity(),linear([[1./scale],[0.]]))
        return SimpleNamespace(encoder=enc,decoder=dec)
    with torch.random.fork_rng(devices=[]):
        pair = [branch(1.),branch(-2.)]
        base = SimpleNamespace(encode=lambda x,t:x/t,decode=linear([[1.,0.],[0.,1.]]))
    return SimpleNamespace(autoencoder=base,moe=SimpleNamespace(experts=pair,n_experts=2))


class NormalBundleTests(unittest.TestCase):
    def test_projection_matches_ridge_solve(self):
        rng = torch.Generator().manual_seed(31)
        for d in (1,2,5):
            with self.subTest(d=d):
                t = torch.randn(4,7,d,generator=rng,dtype=torch.double)
                v = torch.randn(4,7,3,generator=rng,dtype=torch.double)
                t[1,:,0] = 0.
                t[2,:,-1] = t[2,:,0].clone()
                t[3].zero_()
                gram = t.transpose(1,2)@t
                scale = gram.diagonal(dim1=1,dim2=2).mean(1).clamp_min(1.e-12)
                system = gram+1.e-5*scale[:,None,None]*torch.eye(d,dtype=t.dtype)
                expected = t@torch.linalg.solve(system,t.transpose(1,2)@v)
                torch.testing.assert_close(project(t,v),expected,rtol=1.e-9,atol=1.e-10)
                torch.testing.assert_close(project(t.float(),v.float()),expected.float(),
                                           rtol=1.e-4,atol=1.e-5)

    def test_only_tangent_residual_changes_stationarity(self):
        net = lines()
        x = torch.tensor([[1.,-2.],[-1.,4.]],dtype=torch.double)
        args = net,x,torch.tensor([0,1]),torch.eye(2,dtype=x.dtype)
        bias = net.autoencoder.decode.bias
        with torch.no_grad():
            bias[1] = 1.
        radius2 = x.new_tensor(4.)
        self.assertAlmostEqual(differential(*args,radius2)[2].item(),0.)
        with torch.no_grad():
            bias[0] = .3
        inverse,symmetry,loss = differential(*args,radius2)
        for a,b in zip((inverse,symmetry),differential(*args)):
            torch.testing.assert_close(a,b)
        factor = 1./(4*(1+1.e-5)**2)
        self.assertAlmostEqual(loss.item(),.3**2*factor)
        grad = torch.autograd.grad(loss,bias)[0]
        torch.testing.assert_close(grad,x.new_tensor([.6*factor,0.]))

    def test_normal_offset_updates_only_the_encoder(self):
        net = lines()
        x = torch.tensor([[1.,0.],[-1.,0.]],dtype=torch.double)
        noise = x.new_tensor([[0.,-1.],[0.,3.]])
        args = net,x,torch.tensor([0,1]),torch.eye(2,dtype=x.dtype),x.new_tensor(4.),noise
        self.assertAlmostEqual(differential(*args)[2].item(),0.)
        enc = [m.encoder[0].weight for m in net.moe.experts]
        with torch.no_grad():
            enc[0][0,1] = 2.
            enc[1][0,1] = 1.
        # Each change in coordinate is measured through its own decoder derivative.
        loss = differential(*args)[2]
        self.assertAlmostEqual(loss.item(),.025**2*(4.+.25)/2)
        g0,g1,decoder = torch.autograd.grad(loss,enc+[net.autoencoder.decode.weight])
        torch.testing.assert_close(g0,x.new_tensor([[0.,2.]])*.025**2)
        torch.testing.assert_close(g1,x.new_tensor([[0.,.25]])*.025**2)
        torch.testing.assert_close(decoder,torch.zeros_like(decoder))

    def test_tangent_noise_leaves_only_the_coordinate_round_trip(self):
        net = lines()
        x = torch.tensor([[1.,0.],[-2.,0.]],dtype=torch.double)
        args = net,x,torch.tensor([0,1]),torch.eye(2,dtype=x.dtype),x.new_tensor(4.)
        # A pure tangent must not turn the small ridge residual into a full step.
        self.assertAlmostEqual(differential(*args,x)[2].item(),0.)
        with torch.no_grad():
            net.autoencoder.decode.bias[1] = 1.
            for e in net.moe.experts:
                e.encoder[0].weight[0,1] = 1.
        # Normal translation costs nothing in the stationary term but changes z.
        self.assertAlmostEqual(differential(*args)[2].item(),0.)
        self.assertAlmostEqual(differential(*args,x)[2].item(),(1.+.25)/2/4)
