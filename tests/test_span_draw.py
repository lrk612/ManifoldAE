"""Check both uses of the learned score scale and the clean endpoint."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import span_draw as draw
    from echo_basis import MoE_BottleneckNet
    from echo_time import verify
    from span_fit import risk_fit
    from span_inverse import adjust


class DrawTest(unittest.TestCase):
    def test_scaled_sampling_matches_adapter_training(self):
        torch.manual_seed(2)
        x = torch.randn(35,64)
        net = MoE_BottleneckNet(64).eval().requires_grad_(False)
        w = risk_fit(net,x)
        def capture(model,clean,p,seed,routing):
            t = p.new_full((len(x),1),.95)
            h = model.atlas.autoencoder.encode(t*p,t)
            y = torch.stack([clean.autoencoder.decode(m(h)[0]) for m in clean.moe.experts],1)
            g = routing(h,t,y,None)
            output,prob = model(t*p,t)
            torch.testing.assert_close(output,(g[:,:,None]*y).sum(1))
            torch.testing.assert_close(g,prob.squeeze(-1))
        with patch.object(draw,'refit',side_effect=capture):
            sample = draw.calibrated(net,net.autoencoder,w,x,.5,.2,11)
        delta = verify(sample.double(),x.double())
        self.assertLess(max(delta.values()),1.e-9)

    def test_refit_only_changed_charts(self):
        net = MoE_BottleneckNet(64).double().eval().requires_grad_(False)
        x = torch.randn(35,64,dtype=torch.double)
        with torch.no_grad():
            net.moe.gate.expert_embeddings.zero_()
        other,rows = adjust(net,x,[1],'anchor')
        self.assertEqual(rows[0]['points'],len(x))
        self.assertLess(rows[0]['rms1'],rows[0]['rms0'])
        for k,t in net.state_dict().items():
            if not k.startswith('moe.experts.1.decoder.'):
                self.assertTrue(torch.equal(t,other.state_dict()[k]))
