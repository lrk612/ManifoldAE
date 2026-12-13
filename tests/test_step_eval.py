"""Check sampler and chart diagnostics against the same corrected d-dimensional codes."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import step_eval
    from chart_step import Updated
    from core.model import MoE_BottleneckNet
    from cycle_metric import metric
    from pilot import smooth


class StepEvalTests(unittest.TestCase):
    @torch.no_grad()
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state,torch.random.get_rng_state())
        torch.default_generator.manual_seed(71)
        self.base = smooth(MoE_BottleneckNet(4,6,intrinsic_dim=2,n_experts=3),6.).eval()
        self.train = torch.randn(41,4)
        self.x = torch.randn(13,4)
        self.net = Updated(copy.deepcopy(self.base),self.train).eval()

    @torch.no_grad()
    def test_training_calibration_and_zero_step(self):
        scale,transform = metric(self.base,self.train)
        for old,new in zip(self.base.moe.experts,self.net.moe.experts):
            self.assertIsNot(new.encoder.initial,old.encoder)
            torch.testing.assert_close(new.encoder.initial.state_dict(),old.encoder.state_dict())
            torch.testing.assert_close(new.encoder.transform,transform)
            torch.testing.assert_close(new.encoder.scale,scale)
            new.encoder.strength = 0.
        t = torch.linspace(.4,.99,len(self.x))[:,None]
        for hard in (False,True):
            torch.testing.assert_close(self.net(self.x,t,hard),self.base(self.x,t,hard))

    @torch.no_grad()
    def test_clean_and_time_conditioned_inference(self):
        net = self.net
        errors = step_eval.same_cover({'base':self.base,'step':net},self.x,.4)
        self.assertLess(max(errors.values()),1.e-5)
        self.assertLess(step_eval.explicit(net,self.x,.4),1.e-5)
        t = torch.linspace(.4,.98,len(self.x))[:,None]
        u = t*self.x+(1-t)*torch.randn_like(self.x)
        h = net.autoencoder.encode(u,t)
        p = self.base.moe.gate(h).softmax(1)
        z = torch.stack([e.encoder(h,t) for e in net.moe.experts],1)
        self.assertEqual(z.shape,(len(u),3,2))
        clean = torch.stack([e.encoder(h) for e in net.moe.experts],1)
        self.assertGreater(float((z-clean).abs().max()),1.e-3)
        # Decode exclusively from each corrected code, with no skip from h.
        y = torch.stack([net.autoencoder.decode(e.decoder(z[:,k]))
                         for k,e in enumerate(net.moe.experts)],1)
        prediction,w = net(u,t)
        torch.testing.assert_close(w[:,:,0],p)
        torch.testing.assert_close(prediction,(p[:,:,None]*y).sum(1))

    @torch.no_grad()
    def test_reject_old_mix_and_gate_changes(self):
        models = {'base':self.base,'step':self.net}
        def legacy(net,u,t,ts):
            f,p = net.moe.expert_outputs(net.autoencoder.encode(u,t))
            return net.autoencoder.decode((p[:,:,None]*f).sum(1)),p
        with patch.object(step_eval,'sampling_prediction',legacy),self.assertRaises(AssertionError):
            step_eval.same_cover({'step':self.net},self.x,.4)
        self.net.moe.gate.expert_embeddings[0].zero_()
        with self.assertRaisesRegex(ValueError,'chart assignments'):
            step_eval.same_cover(models,self.x,.4)


if __name__=='__main__':
    unittest.main()
