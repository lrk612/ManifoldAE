"""A decoded observation that stays exactly at the input must pass the constraint."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from hinge_room import bound,loss,protect
    from hinge_identity import record
    from core.model import MoE_BottleneckNet


class Margin(unittest.TestCase):
    def test_perfect_reconstruction_both_directions(self):
        net = MoE_BottleneckNet(4,n_experts=3)
        x = torch.randn(2,4)
        initial = torch.tensor([[.4,0.,-1.],[.1,.1,-1.]])
        with patch.object(net.moe.gate,'forward',side_effect=[initial,initial.repeat_interleave(2,0)]), \
             patch('hinge_identity.branch',return_value=x.repeat_interleave(2,0)):
            r = record(net,x)
        self.assertEqual((r['n'],r['identity'],r['fixed']),(4,2,2))
        self.assertEqual((r['room'],r['equal'],r['outside']),(0,0,0))
        self.assertAlmostEqual(r['identity_loss'],.075)

    def test_all_shared_inputs_are_feasible(self):
        x = torch.linspace(0.,.49999,201)
        for alpha in (.05,.5,1.):
            y = bound(x,alpha)
            self.assertTrue((y<.5).all())
            self.assertTrue(((x-y)<1.e-7).all())
            torch.testing.assert_close(.5-y,alpha*(.5-x))
        self.assertEqual(float(bound(torch.tensor(0.),.5)),.25)
        for alpha in (0.,-.1,1.1):
            with self.assertRaises(ValueError):
                bound(x,alpha)

    def test_reconstruction_keeps_shared_support(self):
        net = MoE_BottleneckNet(4,n_experts=3)
        initial = torch.tensor([[.2,-.2,.1],[.1,.1,.1]])
        features = torch.zeros((2,64))
        pairs = torch.tensor([[0,1],[1,0]])
        tape = torch.tensor([[0,1]])
        group = (features,pairs,None,None,tape)
        index = torch.zeros(1,dtype=torch.long)
        with patch.object(net.moe.gate,'forward',return_value=initial):
            self.assertAlmostEqual(float(loss(net,group,index,None)),.075,places=6)
            self.assertAlmostEqual(float(loss(net,group,index,.5)),0.)
            self.assertAlmostEqual(float(loss(net,group,index,1.)),0.,places=6)
            joint = protect(net,group,group,index,'double')
            half = protect(net,group,group,index,'split')
            self.assertGreater(float(joint),0.)
            torch.testing.assert_close(2.*half,joint)

    def test_higher_rival_still_matters(self):
        net = MoE_BottleneckNet(4,n_experts=3)
        group = (torch.zeros((1,64)),torch.tensor([[0,1]]),None,None,torch.tensor([[0]]))
        old = torch.tensor([[.3,.2,.1]])
        decoded = torch.tensor([[.1,.1,.7]])
        with patch.object(net.moe.gate,'forward',side_effect=[decoded,old]):
            value = loss(net,group,torch.zeros(1,dtype=torch.long),.5)
        self.assertAlmostEqual(float(value),.3)


if __name__=='__main__':
    unittest.main()
