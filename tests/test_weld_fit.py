"""Paired decoder training on two deterministic affine charts, without data files."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import weld_fit as wf
    import weld_smooth as ws


class Observations(nn.Module):
    def encode(self,x,t):
        return x/t

    def decode(self,h):
        return h


class Decoder(nn.Module):
    def __init__(self,slope,bias):
        super().__init__()
        self.register_buffer('params',torch.tensor([slope,bias],dtype=torch.double))

    def forward(self,x):
        a,b = self.params
        return torch.stack((a*x[:,0]+b,x[:,1]),1)


def model():
    net = nn.Module()
    net.autoencoder = Observations()
    net.moe = nn.Module()
    net.moe.gate = lambda h:torch.stack((h[:,0],-h[:,0]),1)
    net.moe.experts = nn.ModuleList()
    for slope,bias in ((.5,.1),(1.2,-.05)):
        e = nn.Module()
        e.encoder = nn.Identity()
        e.encoder.strength = 1.
        e.decoder = Decoder(slope,bias)
        net.moe.experts.append(e)
    return net


class WeldFitTests(unittest.TestCase):
    def setUp(self):
        self.net = model()
        self.x = torch.tensor([[-.75,0.],[-.2,.1],[-.1,-.2],[.15,.1],[.6,.3]],dtype=torch.double)

    def data(self):
        train,p,ij,_,w = wf.samples(self.net,[self.x[None]])
        return wf.prepare(self.net,train,p,ij,6),p,w

    def test_each_pair_once_and_balanced_groups(self):
        x,p,ij,tie,w = wf.samples(self.net,[self.x[None]])
        torch.testing.assert_close(x,self.x)
        self.assertEqual(ij.tolist(),[[0,1]]*4)
        torch.testing.assert_close(p[~tie],x[1:4])
        self.assertAlmostEqual(float(p[tie,0].item()),0.,places=9)
        torch.testing.assert_close(w,self.x.new_tensor([1/6,1/6,1/6,1/2]))

    def test_no_temporal_edge_between_runs(self):
        # Independent one-frame runs can share charts but have no switches.
        _,_,_,tie,w = wf.samples(self.net,[self.x[:,None]])
        self.assertFalse(tie.any())
        torch.testing.assert_close(w,self.x.new_full((3,),1/3))
        with self.assertRaises(ValueError):
            wf.samples(self.net,[self.x[[0,-1],None]])

    def test_strict_support_and_empty_expert(self):
        x = self.x.new_tensor([[-.25,0.],[0.,0.],[.25,0.]])
        pair = torch.tensor([[0,1]])
        systems = wf.prepare(self.net,x,x[1:2],pair,4)
        torch.testing.assert_close(systems[0][2],x[1:])
        torch.testing.assert_close(systems[1][2],x[:2])
        with self.assertRaises(ValueError):
            wf.prepare(self.net,x[2:],x[1:2],pair,4)

    def test_contacts_have_separate_blocks_and_correct_direction(self):
        systems,p,_ = self.data()
        F,r = wf.contacts(self.net,systems,p)
        split = len(systems[0][0].c)
        self.assertFalse(F[:,0,split:].any())
        self.assertFalse(F[:,1,:split].any())
        for k,e in enumerate(self.net.moe.experts):
            torch.testing.assert_close(r[:,k],e.decoder(p)-p)
        v = self.x.new_tensor([.1,-.2]).expand_as(p)
        step = 1.e-6
        plus = wf.contacts(self.net,systems,p+step*v)
        minus = wf.contacts(self.net,systems,p-step*v)
        for a,b,j in zip(plus,minus,wf.contacts(self.net,systems,p,v)):
            torch.testing.assert_close((a-b)/(2*step),j,rtol=1.e-6,atol=1.e-8)

    def test_point_loss_and_independent_maps(self):
        systems,_,_ = self.data()
        H,g = wf.point_loss(systems,self.x)
        w = torch.linspace(-.2,.3,g.numel(),dtype=g.dtype).view_as(g).requires_grad_()
        total = sum(len(z) for _,z,*_ in systems)
        cost = .01*w.square().sum()/len(w)
        for (layer,z,x,y,_,_),block in zip(systems,w.split([len(s[0].c) for s in systems])):
            move = layer.design(z)@block
            cost = cost+((y-x+move).square().sum()+.1*move.square().sum())/total
        grad, = torch.autograd.grad(cost,w)
        torch.testing.assert_close(grad,2*(H@w-g))
        fitted = wf.layers(systems,w.detach())
        torch.testing.assert_close(torch.cat([m.coef for m in fitted]),w)
        fitted[0].coef.fill_(9.)
        self.assertFalse(systems[0][0].coef.any())

    def test_vanishing_length_removes_slope_and_direction_losses(self):
        systems,p,w = self.data()
        ref = wf.coefficients(self.net,systems,self.x,p,w)
        self.assertEqual(set(ref),set(wf.TAGS))
        limit = ws.stable(self.net,systems,p,w,self.x,0.)
        self.assertEqual(set(limit),{'unit','slope','secant'})
        for coef in limit.values():
            torch.testing.assert_close(coef,ref['position'])

    def test_restore_preserves_predictions_and_checks_training_source(self):
        systems,p,w = self.data()
        coef = wf.coefficients(self.net,systems,self.x,p,w)['plane']
        maps = wf.layers(systems,coef)
        saved = wf.saved(self.net,self.x,dict(plane=maps))
        with patch.object(wf.torch,'load',return_value=saved):
            restored = wf.restore(self.net,self.x,'test')
            with self.assertRaises(ValueError):
                wf.restore(self.net,self.x.flip(0),'test')
        full = wf.bank(self.net,restored)['plane']
        torch.testing.assert_close(full.moe.gate(p),self.net.moe.gate(p))
        for i,e in enumerate(full.moe.experts):
            u = e.encoder(p)
            torch.testing.assert_close(u,p)
            y = full.autoencoder.decode(e.decoder(u))
            torch.testing.assert_close(y,self.net.moe.experts[i].decoder(p)+maps[i](p))

    def test_cap_rechecks_both_domains_after_decoding(self):
        x = self.x.new_tensor([[.2,0.],[.8,0.]])
        y = self.net.moe.experts[0].decoder(x)
        state = (None,x,x,y,torch.tensor([0]),None)
        move = lambda z:z.new_tensor([.12,0.]).expand_as(z)
        # The source stays valid. Only the destination is lost at full and half steps.
        alpha,n = ws.cap(self.net,0,state,move,x[:1],torch.tensor([[0,1]]),1.)
        self.assertEqual((alpha,n),(.25,0))
        self.assertTrue(ws.membership(self.net,y[:1]+alpha*move(x[:1])).all())

    def test_cap_secants_and_rms_fallback(self):
        x = self.x.new_tensor([[0.],[1.]])
        state = (None,x,x,x+2.,torch.empty(0,dtype=torch.long),None)
        step,n = ws.cap(None,0,state,lambda z:1.5*(z-1.),None,None,3.)
        self.assertEqual(n,1)
        self.assertAlmostEqual(step,.995/1.5)
        self.assertLess(1.5*step,1.)
        self.assertEqual(ws.cap(None,0,state,torch.ones_like,None,None,4.),(0.,0))


if __name__=='__main__':
    unittest.main()
