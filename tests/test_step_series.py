"""Tests for full-dimensional convolutional and tabular chart corrections."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from chart_step import Updated,decode_frame
    from core.model import MoE_BottleneckNet
    from step_eval import explicit,same_cover
    from step_series import evaluate,guard,heldout_edges
    from step_probe import probe
    from pilot import smooth
    from pde.conv_backbone import SpatialMoEBottleneckNet
    from step_field import blocked,training_edges
    from cycle_metric import metric
    from timeseries.temporal import TemporalNet


class StepTransferTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state,torch.random.get_rng_state())
        torch.default_generator.manual_seed(100)

    @torch.no_grad()
    def test_temporal_tangents_use_original_channel_order(self):
        net = MoE_BottleneckNet(72,intrinsic_dim=4,n_experts=3)
        base = TemporalNet(3).double()
        local = net.moe.experts[0].decoder.double()
        z = torch.randn(5,4,dtype=torch.double)
        decode = lambda code:base.decode(local(code))
        y,t = decode_frame(local,base.decoder,z)
        self.assertEqual(y.shape,(5,72))
        torch.testing.assert_close(y,decode(z))
        for i,v in enumerate(torch.eye(4,dtype=z.dtype)):
            ref = torch.func.jvp(decode,(z,),(v.expand_as(z),))[1]
            torch.testing.assert_close(t[:,:,i],ref)
        with self.assertRaises(TypeError):
            decode_frame(local,nn.Sequential(nn.Tanh()),z)

    @torch.no_grad()
    def test_spatial_field_and_batch_accumulation(self):
        net = smooth(SpatialMoEBottleneckNet((2,36,20),64,1,2),4.).double()
        x = torch.randn(73,1440,dtype=torch.double)
        a,b = blocked(net,x)
        f,g = metric(net,x)
        torch.testing.assert_close(a,f)
        torch.testing.assert_close(b,g,rtol=1.e-7,atol=1.e-9)
        net,x = net.float(),x.float()
        model = Updated(copy.deepcopy(net),x,fit=blocked)
        e = model.moe.experts[0]
        base = model.autoencoder
        seq = (base.from_bottleneck,nn.Unflatten(1,base.deep_shape),*base.decoder)
        z = torch.randn(9,1)
        y,t = decode_frame(e.decoder,seq,z)
        ref,df = torch.func.jvp(lambda z:base.decode(e.decoder(z)),(z,),(torch.ones_like(z),))
        torch.testing.assert_close(y,ref)
        torch.testing.assert_close(t[:,:,0],df)
        edges = training_edges(x)
        u,v = edges
        self.assertTrue((u<v).all())
        log = guard(model,x,edges,1.2)
        scores = evaluate(model,x,edges,1.2)
        self.assertEqual(sum(r['next_bad'] for r in log),scores['bad'])
        self.assertLess(explicit(model,x,.3),1.e-5)

    @torch.no_grad()
    def test_selection_is_relative_on_the_training_graph(self):
        net = MoE_BottleneckNet(48,intrinsic_dim=3,n_experts=3)
        net.autoencoder = TemporalNet(2)
        x = torch.randn(62,48)
        model = Updated(copy.deepcopy(net),x)
        log = guard(model,x)
        self.assertGreater(sum(r['edges'] for r in log),0)
        for r in log:
            self.assertLessEqual(r['next_errors'],r['errors'])
            self.assertLessEqual(r['next_bad'],r['bad'])
            if r['sites']:
                self.assertLessEqual(r['next_rms'],r['rms'])
        edges = heldout_edges(x,40)
        ref = evaluate(net,x,edges)
        result = evaluate(model,x,edges)
        self.assertEqual(result['secants'],ref['secants'])
        self.assertEqual(result['bad'],sum(r['next_bad'] for r in log))
        self.assertLess(max(same_cover(dict(base=net,corrected=model),x,.4).values()),1.e-5)
        self.assertLess(explicit(model,x,.4),1.e-5)

    @torch.no_grad()
    def test_clean_differential_includes_the_encoder_step(self):
        net = smooth(MoE_BottleneckNet(7,8,intrinsic_dim=2,n_experts=2),5.)
        x = torch.randn(29,7)
        model = Updated(net,x).double()
        x = x.double()
        b = torch.linalg.qr(torch.randn(29,7,2,dtype=x.dtype)).Q
        out = probe(model,x,b)
        t = x.new_full((len(x),1),.99)
        def predict(v):
            return model(.99*v,t)[0]
        jac = torch.stack([torch.func.jvp(predict,(x,),(v,))[1] for v in b.unbind(2)],2)
        err = torch.linalg.svdvals(jac-b)[:,0]
        self.assertAlmostEqual(out['soft_max'],float(err.max()))
        self.assertEqual(out['soft_bad'],int((err>=1).sum()))
        self.assertLess(out['jvp_check'],1.e-9)


if __name__=='__main__':
    unittest.main()
