from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import span_field as field
    import span_fit as fit


class SpanTest(unittest.TestCase):
    def test_connected_growth(self):
        x = torch.tensor([0.,1.,2.,10.,11.,12.])[:,None]
        s = torch.tensor([[1.,0.]]*2+[[0.,1.]]*4)
        m = fit.collar(x,s,fit.graph(x,2),10.)
        self.assertTrue(m[:3].all())
        self.assertFalse(m[3:,0].any())

    def test_calibration(self):
        s = torch.tensor([[3.,2.,-3.],[1.,3.,-2.]])
        good = s>=0
        a = fit.calibrate(s,good,good)
        self.assertLess(a,1.)
        self.assertTrue(torch.equal((s*a).argmax(1),s.argmax(1)))
        self.assertTrue(fit.band(a*s).equal(good))
        self.assertEqual(fit.calibrate(s,good,~good),1.)

    def test_frozen_encoders_and_raw_residual(self):
        torch.manual_seed(6)
        v = torch.randn(60,75)
        p = torch.linalg.qr(torch.randn(75,64))[0]
        x = v@p*(64/75)**.5
        extra = fit.residual(v,p)
        net = field.MoE_BottleneckNet(64,intrinsic_dim=1,n_experts=2).requires_grad_(False)
        new = fit.adapt(net,x,torch.ones(60,2,dtype=torch.bool),1,8)
        changed = [k for k,t in new.state_dict().items() if not t.equal(net.state_dict()[k])]
        self.assertTrue(changed and all(k.startswith('moe.experts.') and '.decoder.' in k for k in changed))
        s,y = fit.predict(new,x,fit.risk_fit(new,x))
        raw = (y@p.T*(75/64)**.5-v[:,None]).square().mean(-1).sqrt()
        torch.testing.assert_close(raw,fit.error(y,x,extra))
        self.assertTrue(torch.isfinite(s).all())
