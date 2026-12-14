"""Paired switch audits with analytic affine charts and nonconstant gate weights."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from arc_search import pack
    from chart_boundary import locate
    from segment_contact import contact,subdivisions
    from weld_contact import evaluate


class Observation(nn.Module):
    def encode(self,x,t):
        return x/t

    def decode(self,h):
        return h


class Expert(nn.Module):
    def __init__(self,a,b):
        super().__init__()
        self.encoder = nn.Identity()
        self.a,self.b = a,b

    def forward(self,h):
        z = self.encoder(h)
        return self.a*z+self.b,z


class Model(nn.Module):
    def __init__(self,left=(2.,.3),right=(3.,-.1),bias=0.):
        super().__init__()
        self.autoencoder = Observation()
        self.moe = nn.Module()
        self.moe.experts = nn.ModuleList([Expert(*left),Expert(*right)])
        self.moe.gate = lambda h:torch.cat((h+bias,-h),1)

    def forward(self,x,t):
        h = self.autoencoder.encode(x,t)
        w = self.moe.gate(h).softmax(1)
        y = torch.stack([e(h)[0] for e in self.moe.experts],1)
        return (w[:,:,None]*y).sum(1),w


class WeldTests(unittest.TestCase):
    def setUp(self):
        self.path = torch.tensor([[[-1.],[1.]]],dtype=torch.double)

    def test_existing_audit_and_one_search(self):
        path = torch.tensor([[[-1.],[1.],[-1.]],[[.7],[-.2],[.6]]],dtype=torch.double)
        bank = dict(base=Model(),trial=Model((.7,.01),(1.3,.02)))
        with patch('weld_contact.locate',wraps=locate) as locate_once:
            rows = evaluate(bank,path,.25,parts=8)
            self.assertEqual(locate_once.call_count,1)
        curve,v = subdivisions(pack([path])[2],8)
        for row in rows:
            expected = contact(bank[row['tag']],curve,v,.25)
            for key,val in expected.items():
                self.assertAlmostEqual(row[key],val,places=11)

    def test_transition_and_full_soft_derivative(self):
        row, = evaluate(dict(base=Model()),self.path,.25)
        self.assertEqual((row['valid'],row['outside'],row['inaccurate'],row['failed']),(1,1,1,1))
        self.assertAlmostEqual(row['gap_rms'],.1)
        self.assertAlmostEqual(row['velocity_rms'],1.)
        # At x=0, the full derivative is (2+3)/2 + (.3+.1)/2.
        self.assertAlmostEqual(row['soft_velocity_rms'],1.7)
        self.assertAlmostEqual(row['transition_max'],.5*.25)
        self.assertAlmostEqual(row['transition_rms'],((.5**2+.2**2)/2)**.5*.25)
        self.assertAlmostEqual(row['chain_max'],4.)
        self.assertAlmostEqual(row['chain_rms'],((4.**2+3.**2)/2)**.5)

    def test_repaired_and_new_directions(self):
        bank = dict(base=Model(),clean=Model((1.,0.),(1.,0.)),swap=Model((1.,0.),(1.,.4)))
        first,clean,swap = evaluate(bank,self.path,.25)
        self.assertEqual((first['rescued'],first['lost']),(0,0))
        self.assertEqual((clean['rescued'],clean['lost'],clean['failed']),(1,0,0))
        self.assertEqual((swap['rescued'],swap['lost'],swap['failed']),(1,1,1))
        self.assertEqual(clean['transition_rms'],0.)
        self.assertEqual(clean['chain_rms'],0.)

    def test_large_batch_both_directions(self):
        paths = self.path.repeat(519,1,1)
        paths[1::2] = paths[1::2].flip(1)
        row, = evaluate(dict(base=Model()),paths,.25)
        self.assertEqual((row['valid'],row['failed']),(519,519))
        self.assertAlmostEqual(row['chain_rms'],(12.5)**.5)

    def test_moving_gates_and_invalid_data(self):
        for bank,path,unit in [(dict(other=Model(),base=Model()),self.path,.25),
                               (dict(base=Model()),self.path,0.),
                               (dict(base=Model()),self.path.abs(),.25),
                               (dict(base=Model(),trial=Model(bias=.05)),self.path,.25)]:
            with self.assertRaises(ValueError):
                evaluate(bank,path,unit)
        trial = Model()
        trial.moe.experts[0].encoder = different = nn.Linear(1,1).double()
        with torch.no_grad():
            different.bias.fill_(.1)
        with self.assertRaises(ValueError):
            evaluate(dict(base=Model(),trial=trial),self.path,.25)
