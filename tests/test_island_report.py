"""Guard the denominator, fixed witnesses and training-only activation rule."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import island_report as report
    import island_restart as restart
    import island_cycle as cycle
    import island_trace as trace
    from island_follow import paired


class TestCohort(unittest.TestCase):
    def test_pair_denominator(self):
        groups = np.array([0,0,1,2,2])
        active = np.array([[1,0],[1,1],[0,1],[0,1],[1,0]],bool)
        valid = active.copy()
        valid[3,1] = False
        counts = paired(groups,active,valid)
        self.assertEqual(counts,dict(main=2,rest=3,pairs=6,separated=2,accurate=1,covered=4))
        with self.assertRaises(ValueError):
            paired(groups,valid,valid)

    def test_missing_pair(self):
        ref = dict(data_seed='1',test_seed='2',mode='diffusion',seed='11',expert='2',
                   largest='12',points='19',arm='quarter')
        data = [dict(ref,arm=arm,children='2',main='12',rest='7',pairs='84',separated='65',accurate='56')
                for arm in ('axis','island','quarter')]
        report.validate_follow(data,[ref])
        data[2]['pairs'] = '83'
        with self.assertRaises(ValueError):
            report.validate_follow(data,[ref])

    def test_restart(self):
        with patch.object(restart,'rows',return_value=[dict(selected='0')]), \
             patch.object(restart,'network') as net:
            restart.run('test','sphere',11,'cpu')
            net.assert_not_called()

    def test_signed_margin(self):
        from types import SimpleNamespace
        net = SimpleNamespace(moe=SimpleNamespace(gate=lambda x:x))
        x = torch.tensor([[3.,2.,1.],[1.,2.,4.]])
        with patch.object(cycle,'_native',return_value=x),patch.object(cycle,'_features',return_value=x):
            out = cycle.lines(net,torch.eye(3),'torus',torch.ones(1),torch.ones(2))
            torch.testing.assert_close(out,torch.tensor([[[1.,-1.,-2.],[-3.,-2.,2.]]]))

    def test_unclipped_trace(self):
        r = trace.statistics(np.array([.3,.8,1.,10.,11.,1.e17]))
        self.assertEqual(r['over10'],2)
        self.assertEqual(r['over100'],1)
        self.assertEqual(r['maximum'],1.e17)
        self.assertEqual(r['median'],5.5)
