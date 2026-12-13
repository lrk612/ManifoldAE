"""Exact affine and nonlinear controls for temporal chart transitions."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1] / 'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from transition_check import transition_check


def identity(x):
    return x


def model(encode=identity,decode=identity,first=identity):
    base = SimpleNamespace(encode=lambda x,t:x/t,decode=identity)
    pair = [SimpleNamespace(encoder=identity,decoder=first),
            SimpleNamespace(encoder=encode,decoder=decode)]
    gate = lambda h: torch.stack([-h[:,0],h[:,0]],1)
    return SimpleNamespace(autoencoder=base,moe=SimpleNamespace(experts=pair,gate=gate))


class TransitionTests(unittest.TestCase):
    @torch.no_grad()
    def test_invertible_change_of_frame(self):
        x = torch.tensor([[[-1.,3.],[2.,4.],[-2.,3.]]],dtype=torch.double)
        matrix = x.new_tensor([[2.,1.],[0.,-3.]])
        inverse = matrix.inverse()
        net = model(lambda u:u@matrix+4,lambda z:(z-4)@inverse)
        scores = transition_check(net,x,1.)
        self.assertEqual(scores.pop('switch_count'),2)
        self.assertLess(max(scores.values()),1e-12)

    def test_override_and_reversed_transition(self):
        x = torch.tensor([[[1.,0.],[2.,0.]]],dtype=torch.double)
        scale = x.new_tensor([3.,1.])
        net = model(decode=lambda z:z*scale)
        self.assertEqual(transition_check(net,x,1.)['switch_count'],0)
        scores = transition_check(net,x,2.,torch.tensor([[1,0]]))
        self.assertEqual(scores.pop('switch_count'),1)
        expected = dict(gap=4,side=4,transition=4,cycle=12)
        expected = {key:value*2**.5 for key,value in expected.items()}
        expected.update(transition_z=4,cycle_z=4,cycle_jac=2**.5,transition_c1=2**.5)
        for key,value in expected.items():
            for suffix in ('_max','_p95'):
                self.assertAlmostEqual(scores[key+suffix],value)

    @torch.no_grad()
    def test_chain_rule_at_transported_code(self):
        # Two equal but inexact decoders can agree perfectly and still fail C1.
        x = torch.tensor([[[-.5],[2.]]])
        net = model(decode=torch.square,first=torch.square)
        scores = transition_check(net,x,1.)
        self.assertEqual(scores['gap_max'],0.)
        self.assertEqual(scores['side_max'],2.)
        self.assertEqual(scores['transition_max'],12.)  # x^4 - x^2
        self.assertEqual(scores['cycle_max'],252.)       # x^8 - x^2
        self.assertEqual(scores['transition_c1_max'],7.) # (4x^3 - 2x) / 2x
        self.assertEqual(scores['cycle_jac_max'],31.)    # 4x^3 - 1

    def test_trajectory_boundaries_do_not_count(self):
        x = torch.tensor([[[-2.],[-1.]],[[1.],[2.]]])
        scores = transition_check(model(),x,1.)
        self.assertEqual(scores.pop('switch_count'),0)
        self.assertTrue(all(v is None for v in scores.values()))
        with self.assertRaises(ValueError):
            transition_check(model(),x,1.,torch.tensor([[0,1],[2,1]]))
