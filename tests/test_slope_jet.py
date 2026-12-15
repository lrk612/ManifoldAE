"""The train-time analytic derivative must match a neural network JVP."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import slope_fit as fit
    import slope_jet as jet
    from span_field import MoE_BottleneckNet


class JetTest(unittest.TestCase):
    def test_forward_and_gradient(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(127)
            m = jet.smooth(jet.BottleneckNet(64),18.).double().decoder
            x = torch.randn(15,64,dtype=torch.double)
            v = torch.randn(15,2,64,dtype=torch.double)
            y,j = jet.propagate(m,x,v)
            expected = torch.stack([torch.func.jvp(m,(x,),(b,))[1] for b in v.unbind(1)],1)
            torch.testing.assert_close(y,m(x))
            torch.testing.assert_close(j,expected)
            p = m[0].weight
            torch.testing.assert_close(torch.autograd.grad(j.square().sum(),p)[0],
                                       torch.autograd.grad(expected.square().sum(),p)[0])

    def test_inverse_teachers(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(32)
            m = jet.smooth(MoE_BottleneckNet(64,intrinsic_dim=2,n_experts=2),6.).double().eval().requires_grad_(False)
            x = torch.randn(64,64,dtype=torch.double)
            state = dict(meta=dict(observations=fit.digest(x.float())),model=m.autoencoder.state_dict())
            mask = torch.arange(len(x))%2==0
            for arm in ('jet','teacher','identity'):
                with patch.object(jet,'checkpoint',return_value=state):
                    d = jet.directions(('circle',1,11,'clean',0),m,x,arm)
                new = deepcopy(m)
                q = fit.repair(new,m,x[mask],0,8.,arm,None,steps=2,derivatives=(d,mask))
                self.assertLess(q['loss1'],q['loss0'])
                self.assertEqual(q['slope0']<1.e-12,arm=='jet')
