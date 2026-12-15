"""Per-direction switch attribution with a single shared root search."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import hinge_trace as audit
    from segment_contact import contact,subdivisions


class Shift(nn.Module):
    def __init__(self,x,y):
        super().__init__()
        self.register_buffer('offset',torch.tensor([x,y],dtype=torch.double))

    def forward(self,h):
        return h+self.offset,h


class Switch(nn.Module):
    def __init__(self,*experts):
        super().__init__()
        self.moe = nn.Module()
        self.moe.gate = nn.Linear(2,2,bias=False,dtype=torch.double)
        with torch.no_grad():
            self.moe.gate.weight.copy_(torch.tensor([[-10.,0.],[10.,0.]]))
        self.moe.experts = nn.ModuleList(experts)
        self.autoencoder = nn.Module()
        self.autoencoder.encode = lambda x,t:x/t
        self.autoencoder.decode = lambda x:x

    def forward(self,x,t):
        h = self.autoencoder.encode(x,t)
        weights = self.moe.gate(h).softmax(1)
        y = torch.stack([e(h)[0] for e in self.moe.experts],1)
        return (weights[...,None]*y).sum(1),weights


class TransitionTests(unittest.TestCase):
    def setUp(self):
        p = torch.tensor([[-1.,0.]],dtype=torch.double)
        self.data = subdivisions((p,-p,-2*p,-2*p),5)
        self.bank = {'band':Switch(Shift(0.,.05),Shift(.04,.1)),
                     'refine':Switch(Shift(0.,.1),Shift(.04,0.)),
                     'inverse':Switch(Shift(.04,0.),Shift(0.,0.))}

    def test_error_and_membership_are_independent(self):
        with patch.object(audit,'locate',wraps=audit.locate) as solve:
            rows = audit.trace(self.bank,*self.data,1.)
        self.assertEqual(solve.call_count,1)
        self.assertEqual(rows[0]['ok_to_ok'],1)
        self.assertEqual(rows[0]['both_to_both'],1)
        self.assertEqual(rows[1]['ok_to_inaccurate'],1)
        self.assertEqual(rows[1]['both_to_outside'],1)
        self.assertEqual(rows[2]['ok_to_outside'],1)
        self.assertEqual(rows[2]['both_to_ok'],1)
        self.assertEqual((rows[2]['added'],rows[2]['recovered']),(1,1))
        for r in rows:
            full = contact(self.bank[r['tag']],*self.data,1.)
            for key in ('valid','failed','inaccurate','outside'):
                self.assertEqual(r[key],full[key])
            self.assertEqual(sum(v for k,v in r.items() if '_to_' in k),2*r['valid'])
            self.assertEqual(r['failed'],rows[0]['failed']+r['added']-r['recovered'])

    def test_all_sixteen_transitions(self):
        before = torch.arange(4).repeat_interleave(4).view(-1,2)
        after = torch.arange(4).repeat(4).view(-1,2)
        row,_ = audit.compare({'b':after,'a':before},'a')
        self.assertEqual([n for k,n in row.items() if '_to_' in k],[1]*16)
        self.assertEqual((row['valid'],row['failed'],row['recovered'],row['added']),(8,12,3,3))

    def test_hidden_returns_and_reusing_ties(self):
        a = torch.tensor([[1.,0.]],dtype=torch.double)
        b = torch.tensor([[0.,1.]],dtype=torch.double)
        path = subdivisions((a,a+b,-8*a+b,8*a+b),8)
        cases = audit.classify(self.bank,*path,.9)
        expected = torch.tensor([[2,1],[1,2]])
        torch.testing.assert_close(cases['refine'],expected)
        band,refine,_ = audit.compare(cases,'refine')
        self.assertEqual((band['reference'],band['valid'],band['recovered']),('refine',2,2))
        self.assertEqual(refine['failed'],4)

    def test_invalid_pairs_and_changed_gate(self):
        old = torch.tensor([[1,2]])
        for bad in (old[:,0],old+2,old.float(),old-3):
            with self.assertRaises(ValueError):
                audit.compare({'band':old,'new':bad})
        with self.assertRaises(ValueError):
            audit.compare({'other':old})
        with torch.no_grad():
            self.bank['refine'].moe.gate.weight.mul_(2.)
        with self.assertRaisesRegex(ValueError,'encoder and gate'):
            audit.trace(self.bank,*self.data,1.)


if __name__=='__main__':
    unittest.main()
