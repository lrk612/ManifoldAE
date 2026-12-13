"""Time calibration must preserve the clean feature map and its tangent."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from compact_direct import Conditioned


class Features(nn.Module):
    def forward(self,x,sigma):
        # Exact zeros expose even sub-ulp leakage from the time correction.
        return nn.functional.pad(x.tanh()/(1+sigma.square()),(0,62))


class ConditionedTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state,torch.random.get_rng_state())
        torch.default_generator.manual_seed(7)

    def test_clean_identity_after_noisy_updates(self):
        for dtype in (torch.float32,torch.float64):
            with self.subTest(dtype=dtype):
                angle = torch.tensor([.2,.8,1.6],dtype=dtype)
                x = torch.stack((angle.cos(),angle.sin()),1)
                tangent = torch.stack((-angle.sin(),angle.cos()),1)
                base = Features()
                net = Conditioned(base,1.4)
                def sigma(time):
                    t = x.new_full((len(x),1),time)
                    return (1-t)/(t*net.radius)

                noisy = sigma(.8)
                h = base(x,noisy)
                torch.testing.assert_close(net(x,noisy),h,atol=0,rtol=0)
                # Exercise real updates without requiring fused Adam on CPU.
                opt = torch.optim.SGD(net.delta.parameters(),lr=.5)
                for _ in range(2):
                    opt.zero_grad(set_to_none=True)
                    loss = (net(x,noisy)-(h+.1)).square().sum(1).mean()
                    loss.backward()
                    opt.step()
                for p in net.delta.parameters():
                    self.assertTrue(torch.isfinite(p.grad).all())
                    self.assertGreater(float(p.grad.norm()),0.)
                self.assertGreater(float((net(x,noisy)-h).abs().max()),1.e-5)

                clean = sigma(.99)
                def value_and_tangent(module):
                    return torch.func.jvp(lambda a: module(a,clean),(x,),(tangent,))
                torch.testing.assert_close(value_and_tangent(net),value_and_tangent(base),
                                           atol=0,rtol=0)


if __name__=='__main__':
    unittest.main()
