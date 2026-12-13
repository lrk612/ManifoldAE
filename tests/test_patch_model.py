"""Shared nonlinear readout, phase boundary, and signed local coordinates."""
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from patch_basis import Response, chain_jets, quadratic, regress
    from patch_model import Backbone, Model
    from pilot import smooth
    from core.model import MoE_AE


class Early(nn.Module):
    def __init__(self,offset):
        super().__init__()
        self.offset = nn.Parameter(torch.tensor(offset))

    def forward(self,x,t):
        return x+t*self.offset


def example(regular=True):
    s = torch.linspace(-1.,1.,41,dtype=torch.double)[:,None]
    obs = torch.cat((s,s.square()),1)
    h = s*torch.eye(64,dtype=s.dtype)[:1]
    enc = Response(chain_jets(obs,h),.28,'jet')
    dec = regress([(s,h)],obs,torch.ones_like(s,dtype=torch.bool),regular=regular)
    # The fine-tuned decoder saves its values as a parameter.
    dec.values = nn.Parameter(dec.values)
    axes = torch.eye(3,dtype=s.dtype)[:,[2,0]]
    base = Backbone(Early(1.),enc,dec,s.new_tensor([.1,.2,.3]),axes,1.4)
    moe = smooth(MoE_AE(64,1,2),6.)
    with torch.no_grad():
        for expert,offset in zip(moe.experts,(-.65,.65)):
            expert.decoder[-1].bias[0] = offset
    return Model(base,moe)


class PatchModelTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state,torch.random.get_rng_state())
        torch.default_generator.manual_seed(14)
        self.x = torch.tensor([[.1,.2,.3],[.4,.6,-.1],[.2,-.5,.8]])
        self.t = torch.tensor([[.83],[.88],[.97]])

    def test_state_round_trip_excludes_early_checkpoint(self):
        for regular in (True,False):
            net = example(regular)
            data = io.BytesIO()
            torch.save(net.state(),data)
            data.seek(0)
            state = torch.load(data,weights_only=True)
            self.assertFalse(any(k.startswith('autoencoder.early.') for k in state['model']))
            self.assertEqual('autoencoder.dec.second' in state['model'],regular)
            early = Early(-2.)
            restored = Model.restore(early,state)
            self.assertFalse(restored.training)
            self.assertIs(restored.autoencoder.early,early)
            torch.testing.assert_close(restored.autoencoder(self.x,self.t),self.x-2*self.t)
            for hard in (False,True):
                torch.testing.assert_close(restored(self.x,self.t,hard),net(self.x,self.t,hard))
            del state['model']['moe.gate.expert_embeddings']
            with self.assertRaises(ValueError):
                Model.restore(early,state)

    def test_soft_mixes_observations_after_decoding(self):
        net = example()
        base = net.autoencoder
        h = base.encode(self.x,self.t)
        features = [expert(h)[0] for expert in net.moe.experts]
        branches = torch.stack([base.decode(f) for f in features],1)
        weights = net.moe.gate(h).softmax(1)[...,None]
        expected = (weights*branches).sum(1)
        legacy = base.decode((weights*torch.stack(features,1)).sum(1))
        self.assertGreater(float((expected-legacy).abs().max()),.1)
        torch.testing.assert_close(net(self.x,self.t),(expected,weights))
        hard,chosen = net(self.x,self.t,hard=True)
        k = weights[:,:,0].argmax(1)
        torch.testing.assert_close(hard,branches[torch.arange(len(k)),k])
        torch.testing.assert_close(chosen[:,:,0],nn.functional.one_hot(k,2).float())

    def test_soft_gradient_reaches_both_experts_gate_and_readout(self):
        net = example()
        self.x.requires_grad_()
        out,_ = net(self.x,self.t)
        (out-self.x.detach()).square().mean().backward()
        params = [self.x,net.autoencoder.dec.values,net.moe.gate.expert_embeddings]
        for expert in net.moe.experts:
            params.extend((expert.encoder[-1].weight,expert.decoder[-1].weight))
        for p in params:
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(float(p.grad.norm()),0.)
        self.assertIsNone(net.autoencoder.early.offset.grad)

    def test_quadratic_coefficients_under_orientation_reversal(self):
        s = torch.linspace(-1.,1.,41,dtype=torch.double)[:,None]
        axis = s.new_tensor([.6,.8])
        x = 1+s*axis
        y = torch.cat((s.square()+2*s,3*s),1)
        for sign in (1,-1):
            order = s[:,0].argsort(descending=sign<0)
            c,v,a,b,band,d = quadratic(x[order],y[order],2)
            loc = s[order][::4]
            torch.testing.assert_close(c,x[order][::4])
            torch.testing.assert_close(v,sign*axis.expand_as(v))
            torch.testing.assert_close(a,y[order][::4])
            self.assertTrue((band>0).all())
            slopes = torch.cat((2*loc+2,loc*0+3),1)
            torch.testing.assert_close(b,sign*slopes,atol=1.e-7,rtol=1.e-7)
            torch.testing.assert_close(d,d.new_tensor([1.,0.]).expand_as(d),atol=1.e-6,rtol=1.e-6)

    def test_regular_readout_linear_map_from_oppositely_ordered_experts(self):
        s = torch.linspace(-.9,.9,49,dtype=torch.double)[:,None]
        s = s[torch.randperm(len(s))]
        axis = s.new_tensor([3.,0.,4.])
        h = s*axis
        slope = s.new_tensor([2.,-1.])
        y = s*slope+1
        support = torch.cat((s<.3,s>-.3),1)
        readout = regress([(s,h),(-s,h)],y,support,stride=2,regular=True)
        self.assertTrue((readout.directions[:,0]>0).any())
        self.assertTrue((readout.directions[:,0]<0).any())
        t = s.new_tensor([[-1.],[-.32],[0.],[.61],[1.]])
        values,jvp = torch.func.jvp(readout,(t*axis,),(axis.expand(len(t),-1),))
        torch.testing.assert_close(values,t*slope+1)
        torch.testing.assert_close(jvp,slope.expand_as(values),atol=1.e-6,rtol=1.e-6)


if __name__=='__main__':
    unittest.main()
