"""Coupled noise comparisons keep the same point, encoder and in-span noise."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from chord_noise import evaluate
    from pilot import MoE_BottleneckNet,smooth


class TestChordNoise(unittest.TestCase):
    def test_linear_probe_separates_the_complement(self):
        class Linear:
            def encode(self,a,t):
                return a*a.new_tensor([1,1,1,3])
            def decode(self,h):
                return h/h.new_tensor([1,1,1,3])
            def gate(self,h):
                return torch.stack([h[:,3],-h[:,3]],1)
            def __call__(self,h,hard,decode):
                return decode(h),None

        early = Linear()
        net = SimpleNamespace(autoencoder=early,moe=early)
        q = torch.eye(4,dtype=torch.double)[:,:3]*2
        x = torch.zeros(513,4,dtype=torch.double,requires_grad=True)
        eps = x.new_tensor([1.,0.,0.,-2.]).expand_as(x)
        r = evaluate(early,net,x,q,eps,2.)
        self.assertEqual(r['span_flips'],0)
        self.assertEqual(r['complement_flips'],len(x))
        self.assertEqual(r['full_flips'],len(x))
        self.assertEqual(r['span_tv'],0.)
        self.assertAlmostEqual(r['h_ratio'],3.)
        self.assertAlmostEqual(r['phase1_ratio'],1.)
        self.assertAlmostEqual(r['hard_complement_gain'],1.)
        self.assertAlmostEqual(r['hard_full'],.005*5**.5)
        self.assertAlmostEqual(r['phase1_span'],.005)
        self.assertEqual(r['phase1_clean'],0.)

    def test_direct_hard_forward_on_coupled_inputs(self):
        torch.manual_seed(17)
        net = smooth(MoE_BottleneckNet(64),18.).eval().double()
        q = torch.eye(64,dtype=torch.double)[:,:3]
        x = torch.randn(9,3,dtype=torch.double)@q.T
        eps = torch.randn_like(x)
        r = evaluate(net.autoencoder,net,x,q,eps,2.)
        t = x.new_full((len(x),1),.99)
        a,g = net(.99*x+.01*eps,t,hard=True)
        b,f = net(.99*x+.01*eps@q@q.T,t,hard=True)
        self.assertEqual(r['complement_flips'],int((f.argmax(1)!=g.argmax(1)).sum()))
        gain = (a-b).norm()/(.01*(eps-eps@q@q.T)).norm()
        self.assertAlmostEqual(r['hard_complement_gain'],gain.item())
        self.assertAlmostEqual(r['hard_full'],((a-x).norm()/6).item())
