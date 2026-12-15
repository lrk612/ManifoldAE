"""Test new winners without requiring original Quarter checkpoints."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import basin_replay as br


def network(winners,gap,bias):
    def gate(h):
        logits = h.new_zeros(2,8)
        logits[[0,1],list(winners)] = gap
        return logits
    experts = [SimpleNamespace(encoder=lambda h,k=k:(k+1)*h) for k in range(8)]
    moe = SimpleNamespace(gate=gate,experts=experts,
                          expert_outputs=lambda h:(h.new_full((2,8,1),bias),gate(h).softmax(1)))
    return SimpleNamespace(moe=moe,autoencoder=SimpleNamespace(encode=lambda x,t:x,decode=lambda h:h))


class TestBasinReplay(unittest.TestCase):
    def setUp(self):
        self.ds = SimpleNamespace(high=torch.tensor([[-2.],[2.]]),projection_matrix=np.eye(1))
        self.row = dict(data_seed='1',seed='11',expert='9',mode='diffusion',first='51',
                        second='87',u='.25',v='.75',distance='.04',point='original')
        self.x = torch.zeros(10,20,1)
        br._cache.clear()
        self.addCleanup(br._cache.clear)

    def test_fixed_32(self):
        self.assertEqual(len(br.reference()),32)
        self.assertTrue(all(r['mode']=='diffusion' for r in br.reference()))

    def test_new_winners_can_share_or_not_and_use_separate_coordinates(self):
        def curve(i,restart):
            self.assertIn(i,(51,87))
            self.assertTrue(restart)
            return lambda t:np.array([(t-.5)*.32])
        oracle = SimpleNamespace(curve=curve,stats=(0.,2.),pr=torch.eye(1,dtype=torch.double))
        with patch.object(br,'reference',return_value=[self.row]),patch.object(br,'Lorenz',return_value=oracle) as init:
            def run(ids,margin,bias):
                r, = br.replay(network(ids,margin,bias),self.ds,self.x,1,11,'clean','new')
                return r
            same = run((5,5),1.,0.)
            shared = run((1,7),.49,0.)
            good = run((1,7),.5,0.)
            poor = run((1,7),.5,.08)
            init.assert_called_once()
            self.assertEqual((same['point'],same['expert'],same['src']),('original',9,5))
            self.assertEqual((same['mode'],same['source_mode']),('clean','diffusion'))
            self.assertAlmostEqual(same['physical_distance'],.16)
            self.assertAlmostEqual(same['distance'],.04)
            self.assertAlmostEqual(same['code_gap'],.08*.99*6)
            self.assertEqual((shared['distinct'],shared['shared'],shared['separated']),(1,1,0))
            self.assertEqual((good['code_gap'],good['isolated']),('',1))
            self.assertAlmostEqual(good['src_gap'],.08*.99*2)
            self.assertAlmostEqual(good['dst_gap'],.08*.99*8)
            self.assertEqual((poor['left_ok'],poor['right_ok'],poor['isolated']),(0,1,0))
            self.assertAlmostEqual(poor['left'],.06)
            self.row['distance'] = '.4'
            with self.assertRaisesRegex(ValueError,'physical'):
                run((2,2),1.,0.)
