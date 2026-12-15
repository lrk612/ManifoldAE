"""Check fixed-root replay, empty active strata and both control ledgers on CPU."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import slope_fixed as fixed


def network(factors):
    class Chart:
        def __init__(self,gain):
            self.gain = gain

        def __call__(self,h):
            return self.gain*h,h

    gate = lambda h:h.new_zeros(len(h),len(factors))
    moe = SimpleNamespace(gate=gate,experts=list(map(Chart,factors)))
    return SimpleNamespace(moe=moe,autoencoder=SimpleNamespace(
        encode=lambda x,t:x/t,decode=lambda x:x))


class TestSlopeFixed(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[1.,0.],[1.,0.],[.4,0.]],dtype=torch.double)
        self.v = torch.tensor([[0.,1.]],dtype=torch.double).expand_as(self.x)
        self.pairs = torch.tensor([[0,1],[1,2],[2,3]])
        self.base = network([1.,1.,1.,1.25])
        self.new = network([1.,1.,1.1,1.])
        self.active = torch.tensor([False,False,True,True])
        self.events = [dict(id=i,path=0,lo16=i,hi16=i+1,frame=(i+.5)/16.,
                            src=a,dst=b,speed=1.,third=-1) for i,(a,b) in enumerate(self.pairs.tolist())]
        self.events.append(dict(self.events[1],third=3,id=3))
        self.values = {k:fixed.replay(net,self.x,self.v,self.pairs,1.)
                       for k,net in [('base',self.base),('anchor',self.new)]}

    def test_root_index_is_not_a_fractional_frame(self):
        raw = [dict(path='2',frame='17.25'),dict(path='0',frame='0.75')]
        self.assertEqual(fixed.column(raw,'path',torch.long).tolist(),[2,0])
        self.assertEqual(fixed.column(raw,'frame').tolist(),[17.25,.75])
        with self.assertRaises(ValueError):
            fixed.column(raw,'frame',torch.long)

    def test_jvp_and_strata(self):
        summary,cases = fixed.summarize(self.events,self.active,self.values)
        group = {r['sides']:r for r in summary if r['update']=='anchor'}
        self.assertEqual((group['all']['valid'],group['all']['interrupted']),(3,1))
        self.assertEqual((group['all']['rescued'],group['all']['damaged']),(1,1))
        self.assertEqual((group[1]['damaged'],group[2]['rescued']),(1,1))
        self.assertEqual(group['all']['velocity_gap_worse'],1)
        self.assertAlmostEqual(group['all']['velocity_gap_max'],.1)
        self.assertAlmostEqual(group[2]['tie_side_max'],.04)
        self.assertEqual(len(cases),32)
        self.assertTrue(all(int(r['third'])==-1 for r in cases))
        for r in cases:
            self.assertAlmostEqual(r['anchor'],float(self.values['anchor'][r['criterion']][r['id']]))

    def test_empty_strata(self):
        original = self.values['base']
        summary,cases = fixed.summarize(self.events,torch.zeros_like(self.active),
                                       dict(base=original,anchor=original))
        self.assertEqual(len(cases),16)
        for row in summary:
            if row['sides'] in (1,2):
                self.assertEqual(row['valid'],0)
                self.assertNotIn('velocity_gap_p95',row)

    def test_seven_arm_replay_and_guard_against_changed_anchors(self):
        def archive(arm):
            values = self.values[arm]
            return [dict(e,**{f:float(x[i]) for f,x in values.items()})
                    for i,e in enumerate(self.events[:3])]+self.events[3:]
        prior,control = archive('base'),archive('anchor')
        train = torch.tensor([[-1.,0.],[1.,0.]],dtype=torch.double)
        tracks = SimpleNamespace(original=train,at=lambda path,frame,speed:(self.x,self.v))
        args = ('lorenz',1,11,'diffusion',3)
        heads = [dict(stem=fixed.key(*args),expert=i,rounds=int(a),observations=fixed.digest(train))
                 for i,a in enumerate(self.active)]
        def restore(args,arm):
            return self.base if arm=='base' else self.new
        with patch.object(fixed,'source',return_value=SimpleNamespace(high=train)),\
             patch.object(fixed,'Tracks',return_value=tracks),patch.object(fixed,'rows',return_value=heads),\
             patch.object(fixed,'restore',side_effect=restore),patch.object(Path,'mkdir'),\
             patch.object(fixed,'archive',side_effect=[prior,control]*3),patch.object(fixed,'table') as write:
            fixed.run('dummyFixed',*args)
            self.assertEqual([len(a.args[1]) for a in write.call_args_list],[112,28])
            control[0]['velocity_error'] += .01
            with self.assertRaises(AssertionError):
                fixed.run('dummyFixed',*args)
            control[0]['frame'] += 1.
            with self.assertRaisesRegex(ValueError,'identities'):
                fixed.run('dummyFixed',*args)
            self.assertEqual(write.call_count,2)
