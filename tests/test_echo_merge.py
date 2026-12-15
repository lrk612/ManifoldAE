"""Frozen chart restoration and paired evaluations with two sets of expert errors."""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import echo_merge as merge
    from echo_edges import build
    from pilot import MoE_BottleneckNet,smooth


class Identity(nn.Module):
    def encode(self,x,t):
        return x/.99


def example():
    # A linear chart through the anchors that folds just beyond the final anchors.
    net = smooth(MoE_BottleneckNet(2,bottleneck_dim=2,intrinsic_dim=1,n_experts=2),8.)
    net.autoencoder = Identity()
    net.moe.gate = nn.Linear(2,2)
    net.double().eval().requires_grad_(False)
    net.moe.gate.weight.zero_()
    net.moe.gate.bias.copy_(torch.tensor([1.,0.]))
    linear,_,head = net.moe.experts[0].encoder
    linear.weight.zero_()
    linear.bias.zero_()
    linear.weight[:3,0] = torch.tensor([1.,-1.,1.])
    linear.bias[2] = -.9
    head.weight.zero_()
    head.weight[0,:3] = torch.tensor([1.,-1.,-1.03])
    x = torch.zeros((65,2),dtype=torch.double)
    x[:,0] = torch.linspace(-1.,1.,len(x))
    return net,x


class TestEchoMerge(unittest.TestCase):
    def test_learn_reload_and_reject_mismatched_heads(self):
        base,x = example()
        snapshot = deepcopy(base.state_dict())
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/merge.key('circle',1,11,'diffusion',2)
            path.mkdir()
            trained,report,changed = merge.learn(base,x,path)
            self.assertGreater(report[0]['added'],0)
            self.assertLess(report[0]['before'],0.)
            self.assertGreater(report[0]['after'],0.)
            self.assertEqual(report[1]['calls'],0)
            updates = {k for k,v in trained.state_dict().items() if not torch.equal(v,snapshot[k])}
            self.assertEqual(updates,{'moe.experts.0.encoder.2.weight','moe.experts.0.encoder.2.bias'})
            self.assertEqual(changed,len(updates))
            restored = merge.load(path,base)
            torch.testing.assert_close(restored.state_dict(),trained.state_dict(),rtol=0,atol=0)

            # The same tensors under another training mode are not interchangeable.
            other = Path(tmp)/merge.key('circle',1,11,'clean',2)
            other.mkdir()
            saved = torch.load(path/'heads.pth',map_location='cpu',weights_only=True)
            torch.save(saved,other/'heads.pth')
            with self.assertRaises(ValueError):
                merge.load(other,base)
            torch.save(dict(saved,changed=0),path/'heads.pth')
            with self.assertRaises(ValueError):
                merge.load(path,base)
            saved['experts']['0.decoder.0.bias'].add_(1.)
            torch.save(saved,path/'heads.pth')
            with self.assertRaises(ValueError):
                merge.load(path,base)
        with patch.object(merge,'network',return_value=(base,2)):
            with self.assertRaises(ValueError):
                merge.starting('lorenz',1,11,'diffusion',3)
        torch.testing.assert_close(base.state_dict(),snapshot,rtol=0,atol=0)

    def test_existing_and_new_failures_with_distinct_expert_errors(self):
        # Four independent edges. Both gates switch on the first two, then one
        # switch disappears and another is introduced. Only edge 2 is uncovered.
        compare = build(torch.arange(8)[:,None],tracks=4)
        a = torch.eye(2)[[0,1,0,1,0,1,0,0]]
        b = torch.eye(2)[[0,1,0,1,0,0,0,1]]
        old = torch.tensor([[.08,.02],[.02,.02],[.02,.02],[.02,.02],
                            [.02,.13],[.06,.02],[.02,.06],[.03,.04]],dtype=torch.double)
        new = torch.tensor([[.05,.01],[.01,.02],[.02,.12],[.10,.07],
                            [.02,.03],[.02,.06],[.01,.08],[.07,.04]],dtype=torch.double)
        row = compare(new,a,b,previous=old)
        expected = dict(edges=4,changed=2,unavailable=1,before_bad=1,after_bad=1,
                        rescued=1,damaged=1,before_worst=.13,after_worst=.12,
                        before_switches=3,after_switches=3,before_fail=2,after_fail=2,
                        both_edges=2,both_rescued=1,both_damaged=1,left_rescued=1,
                        right_damaged=1,all_rescued=2,all_damaged=2)
        self.assertEqual({k:row[k] for k in expected},expected)
        self.assertEqual(compare(new,a,b),compare(new,a,b,previous=new))
        for invalid in (old[:-1],old[:,:1],-old,old*float('nan'),old*float('inf')):
            with self.assertRaises(ValueError):
                compare(new,a,b,previous=invalid)
