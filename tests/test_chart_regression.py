"""Chart-only regression and independent checks of the decoded mixture."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from chart_regression import build,regress
    from core.model import MoE_AE
    from core.phase2 import sampling_prediction
    from patch_model import Model


class Square(nn.Module):
    def encode(self,x,t):
        return x/t

    def decode(self,f):
        return f.square()

    def forward(self,x,t):
        return x+t


class ChartRegressionTests(unittest.TestCase):
    def test_empty_repeated_and_rank_deficient(self):
        t = torch.arange(3,dtype=torch.double).repeat_interleave(36)
        line = torch.stack((t,2*t),1)
        for z in (line[:0],line[:3],line[:36],line):
            model = regress(z,torch.ones_like(z),2)
            y = model(line)
            self.assertTrue(torch.isfinite(y).all())
            if len(z)<len(line):
                torch.testing.assert_close(y,torch.zeros_like(y))
            else:
                self.assertEqual(len(model.c),3)
                self.assertGreater(float(y.min()),.8)

    def test_smooth_correction_and_far_fallback(self):
        z = torch.linspace(-1.,1.,64,dtype=torch.double)[:,None]
        q = z.new_tensor([[-.12],[.33],[.64]])
        for degree in (1,2):
            fn = regress(z,torch.cat((z,z.square()),1),degree)
            _,derivative = torch.func.jvp(fn,(q,),(torch.ones_like(q),))
            diff = (fn(q+1.e-6)-fn(q-1.e-6))/2.e-6
            self.assertGreater(float(diff.norm()),.5)
            torch.testing.assert_close(derivative,diff,atol=1.e-7,rtol=1.e-6)
            torch.testing.assert_close(fn(q+100),torch.zeros_like(diff))

    def test_codes_gate_and_nonlinear_decode(self):
        with torch.random.fork_rng(devices=[]):
            moe = MoE_AE(2,1,2).double()
            moe.gate = nn.Identity()
            for e,offset in zip(moe.experts,(-.5,.5)):
                e.encoder = nn.Linear(2,1,bias=False).double()
                e.decoder = nn.Linear(1,2).double()
                with torch.no_grad():
                    e.encoder.weight.copy_(torch.tensor([[1.,0.]]))
                    e.decoder.weight.fill_(1.)
                    e.decoder.bias.copy_(torch.tensor([offset,-offset]))
        net = Model(Square(),moe)
        t = torch.linspace(-.35,.35,32,dtype=torch.double)
        train = torch.stack((t,t.square()),1)
        models,_ = build(net,train)
        # Distinct gate inputs but identical scalar codes for the first two points.
        x = t.new_tensor([[.1,-.2],[.1,.2],[100.,0.]])
        time = t.new_full((len(x),1),.9)
        h = net.autoencoder.encode(time*x,time)
        p = net.moe.gate(h).softmax(1)
        for model in (models['linear'],models['quadratic']):
            torch.testing.assert_close(model.autoencoder.encode(time*x,time),h)
            outputs = []
            for old,new in zip(net.moe.experts,model.moe.experts):
                f,z = old(h)
                torch.testing.assert_close(new.encoder(h),z)
                delta = new.decoder.correction(z)
                self.assertGreater(float(delta[0].norm()),.01)
                torch.testing.assert_close(delta[0],delta[1])
                torch.testing.assert_close(delta[-1],torch.zeros_like(delta[-1]))
                outputs.append(f.square()+delta)
            y = torch.stack(outputs,1)
            soft,g = sampling_prediction(model,time*x,time,.8)
            hard,_ = sampling_prediction(model,time*x,time,.8,hard=True)
            torch.testing.assert_close(g,p)
            torch.testing.assert_close(soft,(p[...,None]*y).sum(1))
            torch.testing.assert_close(hard,y[torch.arange(len(x)),p.argmax(1)])
            early,g = sampling_prediction(model,x,time*.5,.8)
            self.assertIsNone(g)
            torch.testing.assert_close(early,net.autoencoder(x,time*.5))
