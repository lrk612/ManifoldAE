"""Replay both sides of a gate rescaling, including the interrupted events."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

TESTS = Path(__file__).resolve().parent
ATLAS = TESTS.parent/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),str(TESTS),*sys.path]):
    import test_weave_flow as sample
    import weave_roots as roots


class TestWeaveRoots(unittest.TestCase):
    def test_bracket_and_direction(self):
        r = dict(path=2,lo16=4,hi16=5,frame=.3,src=1,dst=2,third=-1)
        ids = torch.arange(2)
        a = [r,dict(r,path=3)]
        b = [dict(r,src=2,dst=1,third=0,frame=.3+1.e-12),dict(r,lo16=2,hi16=3)]
        v = roots.compare((ids,a),(ids,b))
        for f in ('paired','missing','extra','direction_errors','third_errors','frame_changed'):
            self.assertEqual(v[f],1)
        self.assertAlmostEqual(v['frame_max'],1.e-12,places=16)
        with self.assertRaises(ValueError):
            roots.compare((ids,a),(ids,[r,r]))

    def check_replay(self,device):
        fixture = sample.TestWeaveFlow()
        fixture.setUp()
        fixture.params['full'] = fixture.params['graph']*fixture.w.new_tensor([1.,1.,.73])
        refs = fixture.evaluate(device)
        refs['full',16]['root_hash'] = 'a'*64
        with patch.object(roots,'cached',return_value=fixture.data):
            data = roots.replay(fixture.ds,fixture.net,fixture.w,fixture.args[3],1.,
                                fixture.params,refs,device)
        self.assertEqual(len(data),4)
        for r in data:
            self.assertEqual(r['before'],r['paired'])
            self.assertEqual(r['after'],r['paired'])
            self.assertEqual(r['id_errors']+r['direction_errors']+r['third_errors'],0)
            self.assertLess(r['frame_max'],1.e-9)
            self.assertEqual(r['reproduced'],1)
            self.assertEqual(r['scaled_reproduced'],(r['scaled'],r['grid'])!=('full',16))

    def test_cpu(self):
        self.check_replay('cpu')

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_gpu(self):
        self.check_replay('cuda')
