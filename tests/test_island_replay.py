"""CPU checks for fixed-point replay, with no Lorenz checkpoints."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import island_replay as ir


def model(margin=None,bias=0.,collision=True):
    def gate(h):
        return h.new_tensor([[1.,0.],[1.,0.]] if margin is None else [[margin,0.],[0.,margin]])
    layer = SimpleNamespace(encoder=torch.zeros_like if collision else torch.clone)
    moe = SimpleNamespace(gate=gate,experts=[layer,layer],
                          expert_outputs=lambda h:(h.new_full((2,2,1),bias),gate(h).softmax(1)))
    return SimpleNamespace(moe=moe,autoencoder=SimpleNamespace(encode=lambda x,t:x,decode=lambda x:x))


class TestReplay(unittest.TestCase):
    def setUp(self):
        self.ds = SimpleNamespace(high=torch.tensor([[-1.],[1.]]))
        self.case = dict(data_seed='1',seed='11',test_seed='451177',mode='clean',arm='quarter',
                         confirmed='1',expert='0',first='3',second='9',top_first='5',top_second='12',
                         restart_u='.25',restart_v='.75',restart_distance='.04',restart_code_gap='0')
        self.curves = []

    def replay(self,models):
        def curve(i,restart):
            def point(t):
                self.curves.append((i,restart,t))
                return np.array([(t-.5)*.08])
            return point
        oracle = SimpleNamespace(curve=curve,stats=(0.,1.),pr=torch.eye(1,dtype=torch.double))
        cases = [self.case]+[dict(self.case,**r) for r in
                             [dict(mode='diffusion'),dict(arm='axis'),dict(confirmed='0'),
                              dict(test_seed='2'),dict(data_seed='2'),dict(seed='17')]]
        with patch.object(ir,'Lorenz',return_value=oracle):
            return ir.replay(self.ds,None,models,1,11,'clean',reference=cases)

    def test_only_top_intervals_once_per_pair(self):
        old,shared,poor,ok = self.replay(dict(quarter=model(),shared=model(.25),
                                              poor=model(.5,.1),ok=model(.5)))
        self.assertEqual(self.curves,[(5,True,.25),(12,True,.75)])
        self.assertEqual(len({r['point'] for r in (old,shared,poor,ok)}),1)
        self.assertEqual((old['src'],old['dst'],old['code_gap']),(0,0,0.))
        self.assertEqual((shared['src'],shared['dst'],shared['separated']),(0,1,0))
        self.assertEqual((poor['separated'],poor['isolated']),(1,0))
        self.assertEqual((ok['shared'],ok['isolated'],ok['code_gap']),(0,1,''))
        self.assertAlmostEqual(ok['right'],.02)

    def test_changed_reference_is_rejected(self):
        for net in (model(.5),model(collision=False)):
            with self.assertRaisesRegex(ValueError,'Top1'):
                self.replay(dict(quarter=net))
        self.case['restart_distance'] = '.03'
        with self.assertRaisesRegex(ValueError,'distance'):
            self.replay(dict(quarter=model()))
