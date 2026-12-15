"""Synthetic independent trajectories, siblings, and archived collision records."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import slope_pairs as sp


class TestSlopePairs(unittest.TestCase):
    def test_two_levels_and_unconnected_tracks(self):
        a = SimpleNamespace(k=2,parents=torch.tensor([0,1,1]),original=None)
        b = SimpleNamespace(k=3,parents=torch.tensor([0,1,2,2]),original=a)
        parent = sp.lineage(b,4)
        self.assertEqual(parent.tolist(),[0,1,1,1])
        score = torch.zeros(2,2,4,dtype=torch.double)
        score[0,0,3],score[0,1,1],score[1,0,0],score[1,1,2] = .1,.1,.1,.1
        error = torch.zeros_like(score)
        error[1,0,2] = .06
        stats,cases = sp.handoffs(score,error,parent)
        self.assertEqual((stats['edges'],stats['switches'],stats['safe']),(2,2,1))
        self.assertEqual((stats['child_switches'],stats['parent_fail']),(1,1))
        self.assertEqual(cases[0]['path'],1)

    def test_sibling_roots_count_once(self):
        # Separate trajectories cross only after projecting onto the first two axes.
        x = torch.zeros(2,2,64,dtype=torch.double)
        x[0,:,0] = x[1,:,1] = torch.tensor([-1.,1.])
        x[1,:,2] = .16
        expert = SimpleNamespace(encoder=lambda h:h[:,:2])
        moe = SimpleNamespace(experts=[expert,expert],gate=lambda h:h.new_zeros((len(h),2)))
        net = SimpleNamespace(moe=moe,autoencoder=SimpleNamespace(encode=lambda p,t:p/.99))
        h = x.flatten(0,1)
        stats,cases = sp.contacts(net,h,moe.gate(h),x,torch.tensor([0,0]),1.)
        self.assertEqual((stats['pairs'],stats['chords'],stats['roots']),(2,2,2))
        self.assertEqual((stats['hermite'],stats['top'],stats['top_over10']),(1,1,1))
        self.assertEqual(len(cases),1)
        self.assertAlmostEqual(cases[0]['distance'],.16)
        self.assertEqual((cases[0]['first'],cases[0]['second']),(0,2))
        self.assertAlmostEqual(cases[0]['u'],.5)
        self.assertAlmostEqual(cases[0]['v'],.5)

    def test_replay_never_uses_source_expert_as_an_index(self):
        tracks = SimpleNamespace(mean=np.zeros(3),sd=np.ones(3),projection=torch.eye(3,dtype=torch.double))
        ref = dict(data_seed=1,seed=11,expert='19',source='severe',first=0,second=2,u=.5,v=.5,
                   test_seed=451172,distance=.2)
        parent = torch.tensor([0,0])
        def read(net,x,unit):
            return x,torch.eye(2),torch.zeros(2,2),None
        def replay():
            return sp.replay(None,tracks,1.,parent,1,11)
        with patch.object(sp,'references',return_value=[ref]),patch.object(sp,'readout',read), \
                patch.object(sp,'restart',lambda seed,i,t:np.array([0.,0.,i/10])):
            result, = replay()
            self.assertEqual((result['isolated'],result['shared'],result['collision']),(1,0,0))
            self.assertIsNone(result['shared_gap'])
            ref['distance'] = .3
            with self.assertRaises(ValueError):
                replay()

    def test_fixed_cohort_and_separate_start(self):
        refs = sp.references()
        self.assertEqual(Counter(r['source'] for r in refs),dict(quarter=32,severe=29))
        for r in refs:
            self.assertEqual(float(r['distance'])>.10,r['source']=='severe')
        for seed in (451177,451172,451174,451175,20261207):
            with self.assertRaises(ValueError):
                sp.observations(SimpleNamespace(),seed)
