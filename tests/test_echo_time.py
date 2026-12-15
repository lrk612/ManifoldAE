"""CPU checks for the noise-dependent chart penalty in calibration and Euler sampling."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import echo_time as schedule
    from echo_gate import Echo
    from learn import experts
    from pilot import MoE_BottleneckNet,smooth


class TestEchoTime(unittest.TestCase):
    def test_excess_variance_ceiling_and_exact_endpoint(self):
        t = torch.tensor([.01,.8,.98,.99,1.],dtype=torch.double)[:,None]
        costs = t.new_tensor([0.,.1,4.,1.e8]).expand(len(t),-1)
        actual = schedule.temper(costs,t)
        variance = (1/t[:3]-1).square()-(1/99)**2
        expected = costs[:3]/(1+costs[:3]*variance/.025**2)
        torch.testing.assert_close(actual[:3],expected)
        self.assertTrue(torch.equal(actual[3:],costs[3:]))
        self.assertTrue((actual[1:]>=actual[:-1]).all())
        self.assertTrue((actual[:3]*variance<=.025**2).all())

    def calibrate(self):
        torch.manual_seed(51)
        self.x = torch.randn(17,64)
        start = smooth(MoE_BottleneckNet(64,n_experts=3),18.).eval().requires_grad_(False)
        self.clean = deepcopy(start)
        self.clean.moe.gate.expert_embeddings.zero_()
        self.w = torch.randn(64,64)*.012
        ck = dict(model=start.autoencoder.state_dict(),meta=dict(observations=schedule.digest(self.x),
                  data_seed=1,seed=11,mode='diffusion'))
        with patch.object(schedule.noise,'fit',self.fit_adapter),\
             patch.object(schedule.noise,'local_time',return_value=.6):
            self.net = schedule.calibrate(SimpleNamespace(high=self.x),start,self.clean,ck,self.w,11,'cpu')

    def fit_adapter(self,model,adapter,x,clock,cfg,routing):
        with torch.no_grad():
            adapter.net[-1].bias.fill_(.04)
        t = x.new_full((len(x),1),.98)
        h = model.autoencoder.encode(t*x,t)+adapter(t*x,t)
        f,_ = experts(model.moe,h)
        y = model.autoencoder.decode(f.flatten(0,1)).view_as(f)
        g = routing(h,t,y,model.moe.gate(h).softmax(1))
        g[:,0].sum().backward()
        grad = adapter.net[-1].weight.grad
        self.assertTrue(torch.isfinite(grad).all() and float(grad.norm())>0)
        self.trained = g.detach()

    def test_clean_gate_and_corrected_sampling(self):
        self.calibrate()
        x,net = self.x,self.net
        clean_gate = Echo(self.clean,self.w,x.new_tensor(1.),'metric')
        for time in (.98,.99):
            t = x.new_full((len(x),1),time)
            h = net.atlas.autoencoder.encode(t*x,t)
            f,_ = self.clean.moe.expert_outputs(h)
            y = self.clean.autoencoder.decode(f.flatten(0,1)).view_as(f)
            s = schedule.dispatch(net.atlas,h,t,y,self.w)
            if time==.99:
                self.assertTrue(torch.equal(h,self.clean.autoencoder.encode(t*x,t)))
                self.assertTrue(torch.equal(s,clean_gate(h)))
            else:
                self.assertFalse(torch.equal(s,clean_gate(h)))
            soft = schedule.timed_weights(s,t)
            hard = torch.nn.functional.one_hot(s.argmax(1),s.shape[1]).to(s)
            for flag,w in [(False,soft),(True,hard)]:
                pred,gate = schedule.phase2.sampling_prediction(net,x*t,t,net.switch_time,flag)
                torch.testing.assert_close(gate,w)
                torch.testing.assert_close(pred,(w[:,:,None]*y).sum(1))
                if not flag and time==.98:
                    torch.testing.assert_close(gate,self.trained)
        t = x.new_full((len(x),1),.35)
        out,gate = schedule.phase2.sampling_prediction(net,t*x,t,net.switch_time)
        self.assertIsNone(gate)
        torch.testing.assert_close(out,net.autoencoder(t*x,t))

    def test_double_reference_detects_untempered_dispatch(self):
        self.calibrate()
        net,x = self.net.double(),self.x.double()
        with patch.object(schedule.phase2,'sampling_prediction',
                          wraps=schedule.phase2.sampling_prediction) as probe:
            deltas = schedule.verify(net,x)
            self.assertEqual(probe.call_count,6)
            self.assertEqual(set(deltas),{'soft_delta','hard_delta'})
            self.assertLess(max(deltas.values()),1.e-9)
        with patch.object(schedule,'temper',side_effect=lambda cost,t:cost):
            with self.assertRaises(AssertionError):
                schedule.verify(net,x)
