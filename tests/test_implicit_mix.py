"""Compact chart support, nonlinear Soft prediction, and the training noise anchor."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from implicit_mix import Supported,supported
    from pair_eval import summarize
    from patch_model import Backbone,Model
    from soft_tangent import tangent_terms
    from step_eval import explicit
    from step_probe import probe
    from transport_fit import anchor
    from verify import probabilities


class Clean(nn.Module):
    def forward(self,x,sigma):
        return x


class Square(nn.Module):
    def forward(self,x):
        return x.square()


class Expert(nn.Module):
    def __init__(self,offset):
        super().__init__()
        self.offset = offset
        self.encoder = nn.Identity()

    def decoder(self,z):
        return z+self.offset

    def forward(self,x):
        return self.decoder(x),x


class ImplicitMixTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[.1,.15],[.3,.1],[.49,0.],[.51,0.],[.1,.5],[0.,.8]],
                              dtype=torch.double)
        base = Backbone(nn.Identity(),Clean(),Square(),self.x.new_zeros(2),torch.eye(2),1.)
        moe = SimpleNamespace(gate=nn.Identity(),n_experts=2,experts=nn.ModuleList([Expert(-1.),Expert(2.)]))
        self.net = Model(base,Supported(moe)).double()

    def test_probabilities_preserve_raw_maximum(self):
        # Several near-tied logits have identical cutoff factors.
        s = self.x.new_tensor([[0.,.04,-8.],[1.,1.,1.],[.6,.1,0.],[-7.,-8.,-9.]])
        w = supported(s)
        self.assertTrue((w>=0).all())
        torch.testing.assert_close(w.sum(1),torch.ones_like(s[:,0]))
        torch.testing.assert_close(w.argmax(1),s.argmax(1))
        self.assertEqual(int(w[s.amax(1,keepdim=True)-s>=.49].count_nonzero()),0)
        torch.testing.assert_close(supported(s+1000.),w)
        torch.testing.assert_close(supported(s[:,:1]),torch.ones_like(s[:,:1]))
        torch.testing.assert_close(probabilities(object(),s),s.softmax(1))

    def test_cutoff_is_c1(self):
        # For two experts the weaker logit's smooth upper gap hits .49 here.
        edge = .49*math.log(15)/(4*math.log(2))
        t = self.x.new_tensor([edge-1.e-6,edge,edge+1.e-6,0.],requires_grad=True)
        p = supported(torch.stack((torch.zeros_like(t),-t),1))[:,1]
        slope, = torch.autograd.grad(p.sum(),t)
        self.assertGreater(float(p[0].detach()),0.)
        self.assertLess(float(p[0].detach()),2.e-10)
        self.assertLess(float(slope[0].abs()),5.e-5)
        torch.testing.assert_close(p[1:3],torch.zeros_like(p[1:3]),atol=1.e-15,rtol=0.)
        torch.testing.assert_close(slope[1:3],torch.zeros_like(slope[1:3]),atol=1.e-12,rtol=0.)
        self.assertAlmostEqual(float(slope[3]),-.25)

    def test_nonlinear_mixture_and_explicit_diagnostics(self):
        x = self.x
        p = supported(x)
        y = torch.stack(((x-1).square(),(x+2).square()),1)
        soft = (p[...,None]*y).sum(1)
        hard = y[torch.arange(len(x)),x.argmax(1)]
        t = x.new_full((len(x),1),.99)
        torch.testing.assert_close(self.net(t*x,t)[0],soft)
        torch.testing.assert_close(self.net(t*x,t,hard=True)[0],hard)
        wrong = (x-p[:,:1]+2*p[:,1:]).square()
        self.assertGreater(float((soft-wrong).abs().max()),1.)
        row = summarize(self.net,x,1.)
        self.assertAlmostEqual(row['hard'],float((hard-x).square().mean().sqrt()))
        self.assertAlmostEqual(row['soft'],float((soft-x).square().mean().sqrt()))
        self.assertLess(row['soft_check'],1.e-12)
        self.assertLess(explicit(self.net,x,.8),1.e-12)

    def test_derivative_audit_keeps_original_overlap(self):
        x = self.x
        v = x.new_tensor([[1.,0.]]).expand_as(x)
        t = x.new_full((len(x),1),.99)
        def fn(u):
            return self.net(u*t,t)[0]
        _,dy = torch.func.jvp(fn,(x,),(v,))
        diff = (fn(x+1.e-6*v)-fn(x-1.e-6*v))/2.e-6
        torch.testing.assert_close(dy,diff,rtol=1.e-6,atol=1.e-7)
        total,_,_,product,inside = tangent_terms(self.net,x,v[...,None])
        raw = (x[:,0]-x[:,1]).abs()<.5
        torch.testing.assert_close(inside,raw)
        torch.testing.assert_close(total,(dy-v).norm(dim=1))
        self.assertLess(float(product.max()),1.e-12)
        row = probe(self.net,x,v[...,None])
        self.assertEqual(row['overlap'],int(raw.sum()))
        self.assertAlmostEqual(row['soft_max'],float(total.max()))

    def test_anchor_weights_each_decoded_expert_before_reduction(self):
        omega = self.x.new_tensor([[.4],[-.2]])
        x = self.x
        seed = 17
        rng = torch.Generator().manual_seed(8791+seed)
        t = .8+.19*torch.rand(len(x),1,dtype=x.dtype,generator=rng)
        h = x+(1.-t)/t*torch.randn(x.shape,dtype=x.dtype,generator=rng)
        for rule in (None,supported):
            w = (h.softmax(1) if rule is None else supported(h))/(1.-t).square()
            w = w*len(x)/w.sum()
            G,H = anchor(self.net,x,omega,seed,weighting=rule)
            a,b = torch.zeros_like(G),torch.zeros_like(H)
            for k,f in enumerate((h-1.,h+2.)):
                q = f@omega
                features = torch.cat((q.sin(),q.cos(),f,torch.ones_like(q)),1)
                a += features.T@(w[:,k,None]*features)
                b += features.T@(w[:,k,None]*f.square())
            torch.testing.assert_close(G,a)
            torch.testing.assert_close(H,b)
