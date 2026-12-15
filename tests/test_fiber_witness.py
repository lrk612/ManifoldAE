"""A fixed coordinate collision constrains a decoder at both endpoints."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import fiber_witness as audit
    import braid_eval


class Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(2,1,bias=False)
        self.decoder = nn.Linear(1,2)
        with torch.no_grad():
            self.encoder.weight.copy_(torch.tensor([[1.,0.]]))
            self.decoder.weight.copy_(torch.tensor([[1.],[0.]]))
            self.decoder.bias.zero_()

    def forward(self,h):
        z = self.encoder(h)
        return self.decoder(z),z


class WitnessTests(unittest.TestCase):
    def setUp(self):
        net = nn.Module()
        net.autoencoder = nn.Module()
        net.autoencoder.encode = lambda x,t:x/t
        net.autoencoder.decode = lambda h:h
        net.moe = nn.Module()
        net.moe.experts = nn.ModuleList([Expert(),Expert()])
        net.moe.gate = nn.Linear(2,2,bias=False)
        net.moe.gate.weight.data.copy_(torch.tensor([[0.,0.],[.25,0.]]))
        self.bank = dict(base=net.double(),child=copy.deepcopy(net))
        self.bank['child'].moe.experts[0].decoder.bias.data[1] = .25
        # One both-owned root, one shared and one exactly on the excluded margin.
        self.q = torch.tensor([[0.,-.125],[0.,.125],[1.,-.25],[1.,.25],[2.,-1.],[2.,1.]],
                              dtype=torch.double)
        self.k = torch.zeros(3,dtype=torch.long)
        self.args = net.moe.gate,None,None,.5,object(),4

    def evaluate(self,first,second):
        with patch.object(audit,'collect',return_value=([],[])) as search, \
             patch.object(audit,'points',side_effect=[first,second]) as refine:
            rows = audit.witness(self.bank,*self.args)
            self.assertEqual((search.call_count,refine.call_count),(1,2))
            return rows

    def test_lower_bound_and_original_counts(self):
        pair = self.q,self.k
        rows = self.evaluate(pair,pair)
        for tag,model in self.bank.items():
            with patch.object(braid_eval,'collect',return_value=([],[])), \
                 patch.object(braid_eval,'points',return_value=pair):
                original = braid_eval.crossings(model,*self.args)
            r = rows[tag]
            self.assertEqual(original,{k:r[k] for k in original})
            self.assertEqual((r['pool'],r['roots'],r['owned_roots']),(3,2,1))
            self.assertEqual((r['root_bound_bad'],r['owned_bound_bad']),(2,1))
            self.assertEqual((r['root_bound_max'],r['owned_bound_max']),(.125,.0625))
        self.assertEqual(rows['base']['root_error_max'],.125)
        self.assertEqual(rows['child']['root_error_max'],.25)

    def test_subtract_decoded_gap_and_strict_threshold(self):
        x = torch.tensor([.2,.25,.8],dtype=torch.double)
        b = audit.bounds(x,x.new_tensor([.1,.25,.2]),x,torch.ones(3,dtype=torch.bool))
        self.assertEqual((b['bound_bad'],b['error_bad']),(1,3))
        self.assertAlmostEqual(b['bound_max'],.3)

    def test_empty_and_changed_witnesses(self):
        empty = self.q[:0],self.k[:0]
        rows = self.evaluate(empty,empty)
        self.assertEqual(rows['base']['root_bound_max'],0.)
        pair = self.q,self.k
        for other in [empty,(self.q.flip(0),self.k),(self.q,self.k+1)]:
            with self.assertRaisesRegex(ArithmeticError,'Changed crossing'):
                self.evaluate(pair,other)
        for layer in ['gate','encoder']:
            with self.subTest(layer=layer):
                child = self.bank['child'].moe
                mod = child.gate if layer=='gate' else child.experts[1].encoder
                mod.weight.data.mul_(1.01)
                with self.assertRaisesRegex(ArithmeticError,'Changed crossing'):
                    self.evaluate(pair,pair)
                mod.weight.data.div_(1.01)


if __name__=='__main__':
    unittest.main()
