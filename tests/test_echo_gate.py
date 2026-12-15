"""The quality gate shares its frozen chart transformations with the denoiser."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import chord_draw as draw
    from echo_gate import Echo,affine,cycle,fit,penalty
    from pilot import MoE_BottleneckNet,smooth


def reference(net,base,h):
    # Run each branch independently, including the clean-time re-encoding.
    y = torch.stack([base.decode(m(h)[0]) for m in net.moe.experts],1)
    t = h.new_full((len(h),1),.99)
    dh = torch.stack([base.encode(.99*v,t)-h for v in y.unbind(1)],1)
    return dh,y


class TestEchoGate(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)
        self.net = smooth(MoE_BottleneckNet(64,n_experts=3),18.).eval().requires_grad_(False)

    def test_weighted_metric_and_degenerate_inputs(self):
        dh = torch.randn(12,3,4,dtype=torch.double)
        dx = dh@torch.randn(4,2,dtype=torch.double)
        dx[0] *= 30
        scale = (dx.square().sum(2,keepdim=True)+.05**2).sqrt()
        a,b = [(v/scale).flatten(0,1) for v in (dh,dx)]
        reg = a.norm()*.001*torch.eye(4,dtype=a.dtype)
        expected = torch.linalg.lstsq(torch.cat((a,reg)),torch.cat((b,b.new_zeros(4,2)))).solution
        torch.testing.assert_close(affine(dh,dx),expected)
        with self.assertRaises(ValueError):
            affine(torch.zeros_like(dh),dx)
        with self.assertRaises(ValueError):
            fit(self.net,torch.ones(9,64))
        err = torch.tensor([0.,.025,.0375,.05],requires_grad=True)
        risk = penalty(err)
        torch.testing.assert_close(risk,torch.tensor([0.,0.,1.,4.]))
        torch.testing.assert_close(torch.autograd.grad(risk.sum(),err)[0],torch.tensor([0.,0.,160.,320.]))

    def test_fit_metric_orientation_and_chunks(self):
        net = self.net.double()
        x = torch.randn(1025,64,dtype=torch.double)
        h = net.autoencoder.encode(.99*x,x.new_full((len(x),1),.99))
        dh,y = reference(net,net.autoencoder,h)
        torch.testing.assert_close(cycle(net.autoencoder,net.moe.experts,h),(dh,y))
        w,s,r = fit(net,x)
        torch.testing.assert_close(r,x.std(0,unbiased=False).norm())
        torch.testing.assert_close(s,h.std(0,unbiased=False).norm())
        torch.testing.assert_close(w,affine(dh,(y-x[:,None])/r))
        # A rectangular readout catches an accidental transpose.
        w = torch.randn(64,5,dtype=x.dtype)*.05
        for arm,error in [('metric',(dh@w).norm(dim=2)),('cycle',dh.norm(dim=2)/s)]:
            gate = Echo(net,w,s,arm)
            expected = net.moe.gate(h)-((error-.025).clamp_min(0)/.0125).square()
            torch.testing.assert_close(gate(h),expected)
            torch.testing.assert_close(gate(h),torch.cat([gate(t) for t in h.split(151)]))

    def test_adapter_gradient_and_sampling(self):
        x = torch.randn(24,64)
        ds = SimpleNamespace(high=x)
        start = self.net
        ck = dict(model=start.autoencoder.state_dict(),
                  meta=dict(data_seed=1,seed=11,mode='diffusion',observations=draw.digest(x)))
        clean = deepcopy(start)
        # Remove the prior's gradient so only the cycle can train the adapter.
        clean.moe.gate.expert_embeddings.zero_()
        w = torch.randn(64,64)*.012
        clean.moe.gate = Echo(clean,w,x.new_tensor(1.),'metric')
        trained = []
        def train(model,adapter,points,clock,cfg,routing):
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            with torch.no_grad():
                adapter.net[-1].bias.fill_(.03)
            t = points.new_full((len(points),1),.72)
            h = model.autoencoder.encode(t*points,t)+adapter(t*points,t)
            g = routing(h,t,None,None)
            g[:,0].sum().backward()
            self.assertGreater(float(adapter.net[-1].weight.grad.norm()),0)
            trained.append(g.detach())
        with patch.object(draw.noise,'fit',train),patch.object(draw.noise,'local_time',return_value=.3):
            net = draw.calibrated(ds,ck,start,clean,1,11,'cpu',timed=True)
        chart = net.atlas
        gate = chart.moe.gate
        self.assertIs(gate.base,chart.autoencoder.backbone)
        self.assertIs(gate.branches,chart.moe.experts)
        self.assertIsNot(gate.base,clean.autoencoder)
        for time in (.72,.99):
            t = x.new_full((len(x),1),time)
            h = chart.autoencoder.encode(t*x,t)
            dh,y = reference(chart,chart.autoencoder.backbone,h)
            s = -(((dh@w).norm(dim=2)-.025).relu()/.0125).square()
            p = draw.timed_weights(s,t)
            if time==.72:
                torch.testing.assert_close(p,trained[0])
            hard = torch.nn.functional.one_hot(s.argmax(1),3).to(p)
            for flag,weights in [(False,p),(True,hard)]:
                pred,g = draw.phase2.sampling_prediction(net,t*x,t,.3,hard=flag)
                torch.testing.assert_close(g,weights)
                torch.testing.assert_close(pred,(weights[:,:,None]*y).sum(1))
