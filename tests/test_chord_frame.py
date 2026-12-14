"""Training spacing and decoder chords in fixed local coordinates."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from chord_frame import ChordCoordinate,adapt,directions,precise_frame
    from observed_step import Coordinate,update
    from patch_model import Model
    from core.model import MoE_AE


class Line(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Sequential(nn.ReLU())

    def encode(self,x,t):
        return x/t

    def decode(self,h):
        return self.decoder(h)


class ChordFrameTests(unittest.TestCase):
    def test_whitened_neighbor_spacing(self):
        # Cross the 512-row query boundary. Measure distances directly in the chart.
        z = torch.randn(515,2,generator=torch.Generator().manual_seed(7),dtype=torch.double)
        z = z@z.new_tensor([[3.,1.],[1.,.5]])+z.new_tensor([9.,-3.])
        L,width = directions(z)
        v = z-z.mean(0)
        cov = v.T@v/len(z)
        diff = z[:,None]-z[None]
        dist = ((diff@torch.linalg.inv(cov))*diff).sum(-1).sqrt()
        dist.fill_diagonal_(torch.inf)
        third = dist.kthvalue(3,dim=1).values.median()
        self.assertAlmostEqual(width,float(third))
        torch.testing.assert_close(L,L.T)
        torch.testing.assert_close(L@L,third.square()*cov)
        self.assertGreater(float(torch.linalg.eigvalsh(L).min()),0.)

    def test_oblique_chords_recover_quadratic_frame(self):
        class Quadratic(nn.Module):
            def forward(self,z):
                x,y = z.unbind(1)
                return torch.stack((x*x,x*y,y*y),1)

        z = torch.tensor([[1.,2.],[-3.,.25]],dtype=torch.double)
        expert = SimpleNamespace(encoder=nn.Identity(),decoder=nn.Identity())
        original = Coordinate(expert,Quadratic(),3,z.new_tensor(1.),z.new_tensor(.1))
        L = z.new_tensor([[.4,-.2],[.3,.7]])
        center,frame = ChordCoordinate(original,L).frame(z)
        # Symmetric finite differences are exact on quadratics for any basis.
        x,y = z.unbind(1)
        jac = torch.stack((2*x,0*x,y,x,0*y,2*y),1).reshape(-1,3,2)
        torch.testing.assert_close(center,original.shared(z))
        torch.testing.assert_close(frame,jac)

    @torch.no_grad()
    def line(self):
        with torch.random.fork_rng(devices=[]):
            moe = MoE_AE(2,1,2)
            moe.gate = nn.Linear(2,2)
            moe.gate.weight.copy_(torch.tensor([[1.,0.],[0.,0.]]))
            moe.gate.bias.copy_(torch.tensor([-1.25,0.]))
            for sign,e in zip((1.,-1.),moe.experts):
                e.encoder = nn.Linear(2,1,bias=False)
                e.encoder.weight.copy_(torch.tensor([[1.,sign]]))
                e.decoder = nn.Sequential(nn.Linear(1,2,bias=False))
                e.decoder[0].weight.copy_(torch.tensor([[1.],[0.]]))
        base = Model(Line(),moe).double().eval().requires_grad_(False)
        grid = torch.arange(1,14,dtype=torch.double)*.25
        train = torch.stack((grid,0*grid),1)
        var = grid.new_tensor(.2)
        raw = update(base,train,var)
        raw.moe.experts[0].encoder.strength = .5
        return raw,grid,train,var

    def test_precise_frame_preserves_float_inverse(self):
        raw,_,train,_ = self.line()
        net,_ = adapt(raw,train)
        net.float()
        x,t = train.float(),train.new_full((len(train),1),.99).float()
        expected = net(t*x,t)
        precise_frame(net)
        a,b = net.moe.experts
        self.assertIs(a.encoder.shared,b.encoder.shared)
        self.assertIsNot(a.encoder.shared,net.autoencoder.base.decoder)
        self.assertEqual(a.encoder.branch[0].weight.dtype,torch.double)
        self.assertEqual(a.decoder[0].weight.dtype,torch.float)
        self.assertEqual(a.encoder.initial.weight.dtype,torch.float)
        y,B = a.encoder.frame(x[:,:1])
        torch.testing.assert_close(y,x)
        torch.testing.assert_close(B[:,:,0],torch.eye(2)[0].expand_as(x))
        torch.testing.assert_close(net(t*x,t),expected)

    def test_adapt_support_and_noisy_forward(self):
        raw,grid,train,var = self.line()
        net,rows = adapt(raw,train,factor=2.)
        self.assertFalse(net.training)
        self.assertEqual(raw.moe.experts[0].encoder.strength,.5)
        self.assertIs(type(raw.moe.experts[0].encoder),Coordinate)
        # Strict support cuts at .75 and 1.75. Both charts have grid spacing .25.
        for k,subset in enumerate((grid[3:],grid[:6])):
            enc = net.moe.experts[k].encoder
            self.assertEqual(rows[k]['n'],len(subset))
            self.assertAlmostEqual(rows[k]['spacing'],float(.5/subset.std(unbiased=False)))
            self.assertEqual(rows[k]['alpha'],1.)
            self.assertEqual(enc.strength,1.)
            torch.testing.assert_close(enc.chords,grid.new_tensor([[.5]]))

        t = grid.new_tensor([[.7],[.99],[.99]])
        x = t*grid.new_tensor([[.2,.33],[.4,-.52],[2.,-.1]])
        u,v = (x/t).split(1,1)
        z = torch.cat((u+v,u-v),1)
        # A width-one chord crosses the ReLU kink even at a negative code.
        b = (z+.5).relu()-(z-.5).relu()
        dz = b*(u-z.relu())/(1.01*b.square()+1.e-12)
        gain = ((var+1./99**2)/(var+((1-t)/t)**2)).clamp_max(1.)
        z = z+gain*dz/torch.sqrt(1+(b*dz/(.05*grid.std(unbiased=False)))**2)
        h = net.autoencoder.encode(x,t)
        torch.testing.assert_close(torch.cat([e.encoder(h) for e in net.moe.experts],1),z)
        p = torch.cat((u-1.25,0*u),1).softmax(1)
        for hard in (False,True):
            w = nn.functional.one_hot(p.argmax(1),2).to(x) if hard else p
            y = (w*z.relu()).sum(1,keepdim=True)
            torch.testing.assert_close(net(x,t,hard),(torch.cat((y,0*y),1),w[:,:,None]))

    def test_unresolved_charts_and_invalid_scale(self):
        z = torch.arange(6,dtype=torch.double)
        for points in (torch.eye(2),torch.stack((z,2*z),1),(z>=3).double()[:,None]):
            with self.subTest(points=points),self.assertRaises(ValueError):
                directions(points)
        for factor in (0.,-1.,float('inf'),float('nan')):
            with self.subTest(factor=factor),self.assertRaises(ValueError):
                adapt(None,None,factor)


if __name__=='__main__':
    unittest.main()
