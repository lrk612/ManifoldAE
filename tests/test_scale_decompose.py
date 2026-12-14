"""Check matched-endpoint attribution against the original switch diagnostic."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from scale_decompose import decompose
    from core.model import MoE_AE
    from patch_model import Model
    from transition_check import _directed,transition_check
    from verify import encode


class Clean(nn.Module):
    def encode(self,x,t):
        return x/t

    def decode(self,h):
        return h+.3*h.square()


class ScaleDecomposeTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(37)
            moe = MoE_AE(3,2,3)
            moe.gate = nn.Identity()
            for e in moe.experts:
                e.encoder = nn.Sequential(nn.Linear(3,2),nn.Tanh())
                e.decoder = nn.Sequential(nn.Linear(2,3),nn.Softplus())
            self.old = Model(Clean(),moe).double().requires_grad_(False)
            self.new = copy.deepcopy(self.old)
            for e in self.new.moe.experts:
                e.decoder[0].weight.mul_(2.)
                e.decoder[0].bias.add_(.3)
        # Owners 0,1,1,2 and 0,0,2,1. No edge between tracks.
        self.x = torch.tensor([[[.3,.2,.1],[.1,.4,.2],[0.,1.,.1],[.1,.2,.4]],
                               [[.5,.1,.1],[.9,.2,.3],[.2,.3,.8],[.1,.6,.3]]],dtype=torch.double)

    def test_worst_matches_original_and_components_close(self):
        self.new.moe.experts[2].decoder[0].weight.mul_(4.)
        data = decompose(self.old,self.new,self.x)
        self.assertEqual([v['winner'] for v in data],['old','new'])
        self.assertNotEqual(data[0]['track'],data[1]['track'])
        for r,model in zip(data,(self.old,self.new)):
            summary = transition_check(model,self.x,1.)
            self.assertEqual(r['switches'],4)
            self.assertAlmostEqual(r[r['winner']+'_c1'],summary['transition_c1_max'],places=11)
            i,j,t,b = (r[k] for k in ('source','target','track','edge'))
            self.assertEqual({i,j},set(self.x[t,b:b+2].argmax(1).tolist()))
            self.assertEqual(r['frame'],b+r['endpoint'])
            x = self.x[t,r['frame']][None]
            self.assertEqual(r['in_both'],int(abs(x[0,i]-x[0,j])<.5))
            for tag,net in [('old',self.old),('new',self.new)]:
                _,stats = _directed(net,i,j,encode(net,x),1.)
                self.assertAlmostEqual(r[tag+'_c1'],float(stats['transition_c1']),places=11)
                self.assertAlmostEqual(r[tag+'_num']/r[tag+'_denom'],r[tag+'_c1'])
            keys = ('source','shift','target')
            self.assertLess(r['closure'],1.e-11)
            self.assertLess(r['c1_closure'],1.e-11)
            self.assertAlmostEqual(sum(r[k+'_proj'] for k in keys),r['delta_norm'])
            self.assertAlmostEqual(sum(r[k+'_c1'] for k in keys)+r['denom_c1'],r['new_c1']-r['old_c1'])
            for k in keys:
                self.assertAlmostEqual(r[k+'_proj']**2+r[k+'_perp']**2,r[k+'_norm']**2)

    def test_bias_shift_only_moves_source_landings(self):
        # A linear shared decoder makes a source bias invisible to its derivative.
        old = copy.deepcopy(self.old)
        old.autoencoder.decode = lambda h:h
        for e in old.moe.experts:
            e.decoder = e.decoder[0]
        new = copy.deepcopy(old)
        for e in new.moe.experts:
            e.decoder.bias.add_(.5)
        for r in decompose(old,new,self.x):
            self.assertAlmostEqual(r['source_norm'],0.)
            self.assertAlmostEqual(r['target_norm'],0.)
            self.assertGreater(r['shift_norm'],0.)
            self.assertAlmostEqual(r['shift_c1'],r['new_c1']-r['old_c1'])

    def test_unchanged_and_no_switch(self):
        for r in decompose(self.old,self.old,self.x):
            for k in ('delta_norm','denom_c1','source_proj','target_proj','shift_proj'):
                self.assertEqual(r[k],0.)
        self.assertEqual(decompose(self.old,self.new,self.x[:,:1]),[])
        self.new.moe.gate = nn.Softmax(dim=1)
        with self.assertRaisesRegex(ValueError,'gate'):
            decompose(self.old,self.new,self.x)
