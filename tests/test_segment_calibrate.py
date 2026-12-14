"""Check model inputs, transport bounds, data-dependent selection and gate gradients."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from segment_calibrate import Transport,deficit,directional,fit,normal,target_loss,update
    from segment_eval import paired
    from segment_select import choose,penalty


class Scores(nn.Module):
    def __init__(self,bias=0.):
        super().__init__()
        self.bias = bias

    def forward(self,h):
        return h[:,:2]+self.bias


class GateTests(unittest.TestCase):
    def test_span(self):
        b = torch.linspace(-4.,4.,121,dtype=torch.double)
        for amplitude in (-200.,-1.,.5,12.):
            y = b+update(b,torch.full_like(b,amplitude))
            self.assertTrue((y.abs()<=4.).all())
            self.assertEqual(y[0],b[0])
            self.assertEqual(y[-1],b[-1])

    def test_live_gate(self):
        c = torch.tensor([[1.,2.]],dtype=torch.double)
        width = c.new_tensor([.3])
        axis = c.new_tensor([[0.,2.]])
        w = c.new_tensor([[1.,-1.]])
        net = Transport(Scores(.5),Scores(),c,width,axis,w)
        h = c.new_tensor([[3.,2.,1.,2.,.99],[3.,2.,1.,2.1,.99],[3.,2.,1.,2.1,.15]])
        out = net(h)
        diff = out-Scores(.5)(h)
        self.assertEqual(float(diff[0].abs().max()),0.)
        self.assertGreater(float(diff[1,0]),0.)
        self.assertGreater(float(diff[1,0]),float(diff[2,0]))
        self.assertLess(float(diff[1,1]),0.)
        torch.testing.assert_close(net(h[1:2]),out[1:2])
        v = h.new_tensor([[0.,0.,0.,1.,0.]]).expand_as(h)
        _,dy = torch.func.jvp(net,(h,),(v,))
        torch.testing.assert_close(dy[0],(1.-(.5/4)**2)*3*w[0])

    def test_features(self):
        x = torch.tensor([[1.,2.],[2.,3.]],dtype=torch.double)
        c = torch.tensor([[.1,2.],[1.2,-.3]],dtype=x.dtype)
        w = x.new_tensor([.3,.7])
        a = x.new_tensor([[1.,2.],[3.,-1.]])
        u = x[:,None]-c
        expected = (u*a).sum(-1)*torch.exp(-.5*(u/w[None,:,None]).square().sum(-1))
        torch.testing.assert_close(directional(x,c,w,a),expected)

    def test_membership_and_third_expert(self):
        idx = torch.tensor([[0,1],[0,1],[1,0]])
        s = torch.tensor([[.1,.3,.4],[.5,.5,1.],[.1,.8,-.4]],requires_grad=True)
        torch.testing.assert_close(deficit(s,idx,0.),torch.tensor([0.,0.,.2]))
        loss = target_loss(s,idx,torch.tensor([True,True,False]))
        loss.backward()
        self.assertGreater(float(s.grad[1,2]),0.)
        self.assertLess(float(s.grad[2,0]),0.)
        self.assertTrue(torch.isfinite(target_loss(s,idx,torch.zeros(3,dtype=torch.bool))))

    def test_plane_and_degenerate_neighborhood(self):
        x = torch.tensor([[0.,0.],[0.,1.],[0.,2.],[0.,3.]],dtype=torch.double)
        v = x.new_tensor([[2.,-3.],[-1.,4.]])
        torch.testing.assert_close(normal(v,x[:2],x,1),v*x.new_tensor([1.,0.]))
        torch.testing.assert_close(normal(v,x[:2],x,2),v)
        with self.assertRaises(ValueError):
            normal(v,x[:2],x,3)

    def test_empty_shared_region(self):
        class Model:
            class moe:
                n_experts = 3
        with patch('segment_calibrate.sites',return_value=None):
            state,record = fit(Model(),Model(),[torch.randn(2,4,5)],1.)
        self.assertEqual(state[-1].shape,(0,3))
        self.assertEqual(record['events'],0)

    def test_subset_penalty(self):
        labels = torch.tensor([0,0])
        old = torch.tensor([-.2,-.1])
        y = torch.tensor([[0.,1.],[1.,0.],[0.,.4],[2.,1.]],requires_grad=True)
        loss = penalty(y,old,labels)
        torch.testing.assert_close(loss,torch.tensor(.15**2))
        loss.backward()
        self.assertEqual(float(y.grad[:2].abs().sum()),0.)
        self.assertGreater(float(y.grad[2,0]),0.)

    def test_selection(self):
        rows = [dict(tag=t,inside=i,tie_fail=a,shared_fail=b,unresolved=n)
                for t,i,a,b,n in [('base',19,4,18,1),('one',7,7,6,2),('span',3,3,22,3)]]
        self.assertEqual(choose(rows),'one')
        self.assertEqual(rows[0]['cost'],42)
        rows[2]['shared_fail'] = 13
        self.assertEqual(choose(rows),'one')
        rows[1]['unresolved'] = 3
        self.assertEqual(choose(rows),'span')

    def test_fixed_replay_counts_removed_pairs_as_losses(self):
        start = torch.tensor([True,True,True,False,False])
        active = torch.tensor([True,True,False,False,True])
        good = torch.tensor([False,True,True,True,True])
        row = paired(start,active,good)
        self.assertEqual(row,dict(n=5,before=3,kept=3,lost_domain=1,lost_landing=1,
                                  gained=1,after=2))
        with self.assertRaises(ValueError):
            paired(start,active[:3],good)
