"""A positive spatial width may change support away from each child's winner."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from core.model import MoE_BottleneckNet
    from drift_width import Width,fit,targets
    from handoff_split import clone,mapping
    from handoff_fit import load


class WidthTest(unittest.TestCase):
    def test_positive_width_keeps_winners_and_survives_load(self):
        torch.manual_seed(129)
        base = MoE_BottleneckNet(8,8,n_experts=3).eval()
        h = torch.randn(120,8)
        for tag in ['constant','adaptive']:
            net = clone(base,torch.tensor([0,2]),torch.randn(2,8),torch.zeros(2),peak=True)
            gate = net.moe.gate
            old = gate(h)
            head = Width(8,2,tag=='constant')
            torch.testing.assert_close(head(h),torch.ones(120,2))
            with torch.no_grad():
                for p in head.parameters():
                    p.normal_(0,5.)
            gate.width = head
            self.assertTrue((head(h)>0).all())
            new = gate(h)
            self.assertTrue(torch.equal(old.argmax(1),new.argmax(1)))
            self.assertFalse(torch.allclose(old,new))
            parents = mapping(net).expand_as(new)
            s = base.moe.gate(h)
            torch.testing.assert_close(torch.full_like(s,-torch.inf).scatter_reduce_(
                1,parents,new,reduce='amax'),s,rtol=0,atol=0)
            cfg = SimpleNamespace(start='x',models='ref',parent='p',device='cpu',fit='test')
            saved = dict(start='x',models='ref',parent='p',tag=tag+'_fit',model=net.state_dict(),peak=True)
            with patch.dict(load.__globals__,checkpoint=lambda p:saved):
                loaded = load(cfg,base,tag+'_fit')
            torch.testing.assert_close(loaded.moe.gate(h),new)

    def test_a_separable_return_and_root_need_different_gains(self):
        v = torch.ones(64,3)
        t = torch.zeros(64,dtype=torch.long)
        up = (-v,t,torch.full((64,),.2))
        low = (v,t,torch.full((64,),1.5))
        cfg = SimpleNamespace(seed=1,batch=32,steps=140)
        with patch('builtins.print'):
            model = fit(torch.cat([-v,v]),up,low,1,'expand',cfg)
        self.assertLess(float(model(-v).mean()),.4)
        self.assertGreater(float(model(v).mean()),1.2)
        self.assertTrue(torch.isfinite(targets(torch.tensor([0.,1.e8]),True)).all())


if __name__=='__main__':
    unittest.main()
