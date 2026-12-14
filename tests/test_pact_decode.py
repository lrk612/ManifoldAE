"""Check gate re-entry, shared searches, and invariance to the chosen gate."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from pact_common import Union,matched
    from pact_decode import penalty,winners,training_ties
    from pact_readout import check
    from pact_surface import chords


class DecoderTests(unittest.TestCase):
    def test_both_charts_must_beat_third_expert(self):
        s = torch.tensor([[0.,.2,.7],[1.,1.,0.]],requires_grad=True)
        label = torch.tensor([[0,1],[0,1]])
        p = penalty(s,label)
        self.assertAlmostEqual(p.item(),.225)
        p.backward()
        torch.testing.assert_close(s.grad,torch.tensor([[-.5,0.,.5],[0.,0.,0.]]))
        torch.testing.assert_close(winners(s).sum(1),torch.ones(2))

    def test_linear_tie(self):
        class Model:
            class autoencoder:
                @staticmethod
                def encode(x,t):
                    return x
            class moe:
                @staticmethod
                def gate(h):
                    return torch.cat([h,-h],1)
        p = torch.tensor([[-1.]],dtype=torch.double)
        x,v,label,count = training_ties(Model(),(p,-p,-2*p,-2*p))
        self.assertEqual((count['valid'],label.tolist()),(1,[[1,0]]))
        self.assertLess(x.abs().max().item(),1.e-10)
        self.assertAlmostEqual(v.item(),1.)

    def test_gate_union_has_no_extra_members(self):
        a = nn.Identity()
        b = nn.Linear(3,3,bias=False)
        b.weight.data.copy_(-torch.eye(3))
        s = torch.tensor([[1.,2.,3.],[3.,2.7,0.]])
        def member(v):
            return v.amax(1,keepdim=True)-v<.5
        self.assertTrue(torch.equal(member(Union([a,b])(s)),member(a(s))|member(b(s))))
        flag,good,apart = matched(s,torch.zeros_like(s),torch.tensor([1]))
        self.assertEqual((bool(flag),bool(good),bool(apart)),(False,True,True))

    def test_neighbors_are_undirected_and_unduplicated(self):
        x = torch.tensor([[0.],[2.],[3.],[3.]])
        a,b,c,d = chords(x,2)
        self.assertTrue((a<b).all())
        torch.testing.assert_close(c,b-a)
        torch.testing.assert_close(c,d)
        with self.assertRaises(ValueError):
            chords(x,4)

    def test_only_local_decoder_parameters_can_change(self):
        import copy
        net = nn.Module()
        net.moe = nn.Module()
        net.moe.experts = nn.ModuleList([nn.Module()])
        net.moe.experts[0].decoder = nn.Linear(2,3)
        net.moe.gate = nn.Linear(3,2)
        second = copy.deepcopy(net)
        second.moe.experts[0].decoder.bias.data.zero_()
        check(net,second)
        second.moe.gate.bias.data.add_(1.)
        with self.assertRaises(ValueError):
            check(net,second)
