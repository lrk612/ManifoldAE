"""Preservation of Soft output, collision cuts and trajectory-aware directions."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from handoff_fit import audit
    from handoff_split import clone,cut,direction,mapping
    from core.model import MoE_BottleneckNet


class HandoffSplit(unittest.TestCase):
    def test_cloned_soft_output_survives_change_of_hard_owner(self):
        torch.manual_seed(183)
        net = MoE_BottleneckNet(8,8,n_experts=3).eval()
        gate = net.moe.gate = torch.nn.Linear(8,3)
        with torch.no_grad():
            gate.weight.zero_()
            gate.bias.copy_(torch.tensor([.4,0.,-1.]))
        # Chart 0 splits evenly, chart 2 sends all its mass to its clone.
        model = clone(net,torch.tensor([2,0]),torch.zeros(2,8),torch.tensor([1000.,0.]))
        self.assertEqual(mapping(model).tolist(),[0,1,2,2,0])
        x = torch.randn(7,8)
        t = torch.linspace(.1,.99,len(x))[:,None]
        self.assertEqual(audit(net,model,x,'contrast')['changed_parent'],len(x))
        torch.testing.assert_close(model(x,t)[0],net(x,t)[0])
        self.assertEqual(len(net.moe.experts),3)
        child,parent = model.moe.experts[4],model.moe.experts[0]
        self.assertNotEqual(child.decoder[0].weight.data_ptr(),parent.decoder[0].weight.data_ptr())

    def test_contrast_chooses_a_nonmedian_cut_with_margin(self):
        h = torch.arange(101,dtype=torch.double)[:,None]
        roots = h[torch.tensor([[18,32],[31,19]])]
        w,b,stats = cut(h,roots,h.diff(dim=0),'contrast')
        gap = roots@w+b
        self.assertEqual(stats['separated'],2)
        self.assertTrue(((gap.amin(1)<-.5)&(gap.amax(1)>.5)).all())
        self.assertAlmostEqual(float((h@w+b).abs().quantile(.1)),.5)

    def test_flow_agrees_with_rank_one_rayleigh_solution(self):
        step = torch.tensor([[3.,1.],[1.,1.]],dtype=torch.double)
        delta = step.new_tensor([[1.,2.]])
        gram = step.T@step/len(step)
        gram.diagonal().add_(.01*gram.diagonal().mean())
        expected = torch.linalg.solve(gram,delta[0])
        w = direction(step,delta,step,'flow')
        torch.testing.assert_close(w.norm(),w.new_tensor(1.))
        self.assertAlmostEqual(float((w@expected).abs()/expected.norm()),1.)

    def test_peak_preserves_all_parent_margins_but_can_reweight_soft(self):
        torch.manual_seed(19)
        net = MoE_BottleneckNet(8,8,n_experts=3).eval()
        model = clone(net,torch.tensor([2,0]),torch.randn(2,8),torch.zeros(2),peak=True)
        h = torch.randn(40,8)
        h[0].zero_()
        a,b = net.moe.gate(h),model.moe.gate(h)
        parent = mapping(model).expand_as(b)
        maxima = torch.full_like(a,-torch.inf).scatter_reduce_(1,parent,b,reduce='amax')
        torch.testing.assert_close(maxima,a,rtol=0,atol=0)
        self.assertFalse(torch.allclose(torch.zeros_like(a).scatter_add_(1,parent,b.softmax(1)),
                                        a.softmax(1)))

    def test_narrow_keeps_the_center_plane(self):
        torch.manual_seed(717)
        h = torch.randn(200,5,dtype=torch.double)
        roots = h[:20].view(10,2,-1)
        a,b,wide = cut(h,roots,h.diff(dim=0),'center')
        u,v,thin = cut(h,roots,h.diff(dim=0),'narrow')
        torch.testing.assert_close((h@a+b)/a.norm(),(h@u+v)/u.norm())
        self.assertGreaterEqual(thin['separated'],wide['separated'])
        self.assertAlmostEqual(float((h@u+v).abs().quantile(.025)),.5)


if __name__=='__main__':
    unittest.main()
