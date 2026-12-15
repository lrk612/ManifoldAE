"""Chart invariance, sampler agreement, and gradients along independent student paths."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from fiber_fit import frozen
    from fiber_path import advance,path,predict,rollout
    from core.model import MoE_BottleneckNet
    from core.phase2 import sampling_prediction


class Fiber(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4832)
        self.net = MoE_BottleneckNet(8,8,intrinsic_dim=2,n_experts=3).eval()
        self.noise = torch.randn(7,8)

    def test_only_expert_decoders_may_change(self):
        other = copy.deepcopy(self.net)
        with torch.no_grad():
            other.moe.experts[2].decoder[0].weight.mul_(2.)
        frozen(self.net,other)
        for key in ('moe.experts.0.encoder','moe.gate','autoencoder.decoder','autoencoder.time_embed'):
            m = copy.deepcopy(other)
            with torch.no_grad():
                next(m.get_submodule(key).parameters()).add_(.01)
            with self.assertRaises(ValueError):
                frozen(self.net,m)
        other.moe.gate.scale = 3.456
        with self.assertRaises(ValueError):
            frozen(self.net,other)

    def test_actual_mixed_prediction(self):
        x = self.noise
        t = torch.linspace(.4,.99,len(x))[:,None]
        mask = torch.arange(len(x))%2==0
        a,b = [self.net(x,t,hard=k)[0] for k in (True,False)]
        torch.testing.assert_close(predict(self.net,x,t,mask),torch.where(mask[:,None],a,b))

    def test_short_paths_touch_both_endpoints_and_different_modes(self):
        for field in (True,False):
            bank = path(self.net,self.noise,.93,field)
            times,dt,states = bank
            n = len(self.noise)
            rows = torch.tensor([0,n,2*n*(len(times)-3)-1])
            child = copy.deepcopy(self.net).requires_grad_(False)
            for expert in child.moe.experts:
                with torch.no_grad():
                    expert.decoder[2].bias.add_(.1)
                expert.decoder.requires_grad_(True)
            for steps in (1,4):
                zero = rollout(self.net,bank,rows,steps,field)
                self.assertLess(float(zero.detach().abs().max()),1.e-5)
                want = []
                for r in rows.tolist():
                    j,hard,i = 4+r//(2*n),bool((r//n)%2),r%n
                    x = states[j-steps,int(hard),i:i+1]
                    gain = 1.
                    for t in times[j-steps:j]:
                        t = t.view(1,1)
                        y = sampling_prediction(child,x,t,.93,hard)[0]
                        x = advance(x,y,t,dt,field)
                        gain = gain*(1.-dt/(1.-t))
                    want.append((x-states[j,int(hard),i])/(1.-gain))
                actual = rollout(child,bank,rows,steps,field)
                torch.testing.assert_close(actual,torch.cat(want),atol=2.e-6,rtol=1.e-4)
                actual.square().sum().backward()
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in child.parameters()))
                self.assertFalse(any(p.grad is not None for p in self.net.parameters()))

    def test_too_few_steps(self):
        with self.assertRaisesRegex(ValueError,'four'):
            path(self.net,self.noise,.989,False)


if __name__=='__main__':
    unittest.main()
